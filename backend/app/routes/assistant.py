"""DBLP assistant API with local Agentic RAG and deterministic offline fallback."""
import json
import re
import logging
import hashlib
import time
from collections import OrderedDict
from threading import RLock
from uuid import uuid4
from fastapi import APIRouter, Query
from fastapi.responses import StreamingResponse
from ..schemas.models import AssistantQueryRequest, AssistantQueryResponse, AssistantExportRequest
from ..services import assistant_tools as tools
from ..services.assistant_claim_validation import (
    ClaimValidationError, make_claims, validate_claims,
)
from ..schemas.models import AssistantCalculation, AssistantSource
from ..services.local_query_interpreter import (
    INTERPRETER_VERSION, interpret_question,
)
from ..services.year_filters import DASHED_YEAR_RANGE, DECADE_PHRASE, parse_year_filter, strip_year_filter
from ..services.assistant_query_planner import (
    PLANNER_VERSION, generate_grounded_answer, interpret_database_question,
)
from ..services.agentic_rag import (
    DEFAULT_MODEL, ask_agentic_rag, is_ollama_ready, stream_agentic_rag,
)
from ..services.paper_export import build_export

router = APIRouter(prefix="/api/assistant", tags=["AI Research Assistant"])
logger = logging.getLogger(__name__)
_ANSWER_CACHE_TTL_SECONDS = 60
_ANSWER_CACHE_MAX_ENTRIES = 128
_answer_cache: OrderedDict[str, tuple[float, AssistantQueryResponse]] = OrderedDict()
_answer_cache_lock = RLock()


def _cache_key(query: str) -> str:
    normalized = ' '.join(query.casefold().split())
    material = f"{tools.database_version()}\0{tools.retrieval_version()}\0{INTERPRETER_VERSION}\0{PLANNER_VERSION}\0year-filter-v2\0{normalized}".encode('utf-8')
    return hashlib.sha256(material).hexdigest()


def _cached_answer(key: str) -> AssistantQueryResponse | None:
    now = time.monotonic()
    with _answer_cache_lock:
        value = _answer_cache.get(key)
        if value is None:
            return None
        expires_at, response = value
        if expires_at <= now:
            del _answer_cache[key]
            return None
        _answer_cache.move_to_end(key)
        return response


def _remember_answer(key: str, response: AssistantQueryResponse) -> None:
    with _answer_cache_lock:
        _answer_cache[key] = (time.monotonic() + _ANSWER_CACHE_TTL_SECONDS,
                              response.model_copy(deep=True))
        _answer_cache.move_to_end(key)
        while len(_answer_cache) > _ANSWER_CACHE_MAX_ENTRIES:
            _answer_cache.popitem(last=False)


def _source(evidence: tools.Evidence) -> dict:
    row = evidence.row
    if evidence.kind == 'author':
        return {'kind': 'author', 'id': int(row['author_id']), 'title': row['name'],
                'href': f"/authors/{int(row['author_id'])}",
                'detail': 'Author name record; homonyms may be grouped.'}
    if evidence.kind == 'venue':
        return {'kind': 'venue', 'id': int(row['venue_id']), 'title': row['name'],
                'href': f"/venues/{int(row['venue_id'])}"}
    if evidence.kind == 'paper':
        return {'kind': 'paper', 'id': int(row['publication_id']),
                'title': row.get('title') or '(title unavailable)',
                'href': f"/papers/{int(row['publication_id'])}",
                'detail': f"DBLP key {row['db_key']}; year {row['year'] if row['year'] is not None else 'unavailable'}"}
    if evidence.kind == 'topic':
        return {'kind': 'topic', 'id': int(row['topic_id']), 'title': row['topic_name'],
                'href': f"/topics/{int(row['topic_id'])}",
                'detail': 'title-based project classification'}
    raise ValueError('Unsupported source kind')


def _calculation(evidence: tools.Evidence) -> dict:
    return {'description': evidence.calculation or evidence.kind,
            'filters': evidence.filters or {},
            'result': evidence.row,
            'database_version': tools.database_version()}


def _zero_match_calculation(kind: str, value: str) -> dict:
    return {'description': f'Exact case-insensitive {kind} lookup returned zero records',
            'filters': {'exact_value': value, 'comparison': 'lower(trim(stored_name))=lower(trim(bound_value))'},
            'result': {'match_count': 0}, 'database_version': tools.database_version()}


def _answer(status: str, text: str, *, sources: list[dict] | None = None,
            calculations: list[dict] | None = None, code: str | None = None,
            request_id: str | None = None) -> AssistantQueryResponse:
    request_id = request_id or str(uuid4())
    source_models = [AssistantSource(**source) for source in (sources or [])]
    calculation_models = [AssistantCalculation(**calculation)
                          for calculation in (calculations or [])]
    claims = []
    if text.strip() and (source_models or calculation_models):
        try:
            claims = make_claims(text, source_models, calculation_models)
            validate_claims(text, source_models, calculation_models, claims)
        except ClaimValidationError as exc:
            logger.warning('Assistant claim rejected request_id=%s category=%s',
                           request_id, type(exc).__name__)
            return AssistantQueryResponse(
                status='unavailable',
                answer='The DBLP evidence could not be validated for display. Please retry.',
                request_id=request_id, limitation_code='claim_validation_failed')
    return AssistantQueryResponse(status=status, answer=text, request_id=request_id,
                                  limitation_code=code, sources=source_models,
                                  calculations=calculation_models, claims=claims)


def _year_bounds(question: str) -> tuple[int | None, int | None]:
    year_filter, _ = parse_year_filter(question)
    if not year_filter:
        return None, None
    return year_filter.get('year_from'), year_filter.get('year_to')


_YEAR_FILTER = (rf'(?:{DECADE_PHRASE}|{DASHED_YEAR_RANGE}|'
                r'(?:(?:from|between)\s+(?:19|20)\d{2}\s+(?:to|and|through)|in|during|since|before|after)'
                r'\s+(?:19|20)\d{2})')
_YEAR_PHRASE = rf'(?:\s+{_YEAR_FILTER})?'
# Words that say how to rank or count, not which papers. Anything else in a question is a condition.
_GENERAL_WORDS = frozenset(
    'a all an and are at by can count database dataset dblp descending did do does find for get give had has have highest i in is '
    'biggest journal journals largest list me most number of on order overall paper papers per please productive prolific publication '
    'publications publish published publishes publishing rank ranked ranking researcher researchers author authors '
    'show tell the their there these top total venue venues volume was were what which who whose with written wrote '
    'year years you'.split())
_NUMBER_WORDS = {'one': 1, 'two': 2, 'three': 3, 'four': 4, 'five': 5,
                 'six': 6, 'seven': 7, 'eight': 8, 'nine': 9, 'ten': 10}
# A number word counts only in ranking position, attached to the ranked noun.
# Elsewhere, as in a venue name ("top authors at Five Journal"), it stays a
# condition the plain ranking must not silently ignore.
_RANKING_NUMBER_WORD = re.compile(
    rf'\b(?:top|rank(?:ing|ed)?|which|show|list|find|give|get|me|the|of)[\s-]+'
    rf'({"|".join(_NUMBER_WORDS)})\s+(?:most\s+(?:prolific|productive)\s+|largest\s+|biggest\s+|top\s+)?'
    r'(?:venues?|journals?|authors?|researchers?|topics?)\b'
    rf'|^\s*({"|".join(_NUMBER_WORDS)})\s+(?:most\s+(?:prolific|productive)\s+(?:authors?|researchers?)'
    r'|(?:venues?|journals?|authors?|researchers?|topics?)\s+with\s+the\s+most\s+(?:papers|publications)'
    r'|(?:largest|biggest)\s+(?:venues?|journals?|topics?)'
    r'|top\s+(?:venues?|journals?|authors?|researchers?|topics?))\b', re.I)


def _has_other_condition(question: str) -> bool:
    """True when a ranking question names something the plain ranking would silently ignore."""
    _, match = parse_year_filter(question)
    if match:
        question = question[:match.start()] + ' ' + question[match.end():]
    number_word = _RANKING_NUMBER_WORD.search(question)
    if number_word:
        start, end = number_word.span(1 if number_word.group(1) else 2)
        question = question[:start] + ' ' + question[end:]
    return any(word not in _GENERAL_WORDS and not (word.isdigit() and len(word) < 4)
               for word in re.findall(r'\w+', question.lower()))


_CITATION_QUESTION = re.compile(
    r"\b(?:cited|cites|citing|citations|h-?index|hirsch|impact factor|citation (?:counts?|numbers?|totals?|rates?|rank\w*))\b")
_AFFILIATION_QUESTION = re.compile(
    r"\b(?:which|what|top|best|leading)\s+(?:\w+\s+){0,2}(?:institutions?|universit(?:y|ies)|employers?|company|companies)\b"
    r"|\baffiliat\w+\b|\bwho\b.*\bworks? (?:at|for)\b|\bwhere do(?:es)?\b.*\bwork\b"
    r"|\b(?:university|institution)\s+(?:papers|publications|researchers|authors)\b")
_INFLUENCE_QUESTION = re.compile(r"\b(?:influential|most impactful|highest[- ]impact)\b")
# Wording that asks for the missing data wherever it appears, even after a topic.
_CITATION_REQUEST = re.compile(
    r"\b(?:most|highest|fewest|top|how many|number of)[\s-]+(?:\w+\s+)?(?:cited|citations)\b|\bcitation counts?\b")
_AFFILIATION_REQUEST = re.compile(r"\b(?:from|by)\s+(?:\w+\s+){0,3}(?:university|institutions?)\b")
_TOPIC_START = re.compile(
    r"\b(?:about|related to|regarding|titled|on the topic of|(?:papers?|publications?|articles?|research|work|studies)\s+(?:on|in))\b")


def _missing_data_answer(q: str) -> AssistantQueryResponse | None:
    """Refuse questions about data DBLP does not have, before any model sees them."""
    # A topic or title may mention these words ("papers about citation networks").
    text = re.sub(r"[\"“][^\"”]*[\"”]", " ", q.lower())
    asked = _TOPIC_START.split(text, maxsplit=1)[0]
    if _CITATION_QUESTION.search(asked) or _CITATION_REQUEST.search(text):
        return _answer('unavailable',
                       'Citation data is not part of this DBLP dataset, so citation counts, h-index and most-cited lists are not available. Publication counts, venues, years and coauthors are.',
                       code='citation_data_unavailable')
    if _AFFILIATION_QUESTION.search(asked) or _AFFILIATION_REQUEST.search(text):
        return _answer('unavailable',
                       'Affiliations are not part of this DBLP dataset, so questions about universities, institutions or employers cannot be answered. Publication counts, venues, years and coauthors are available.',
                       code='affiliation_data_unavailable')
    if _INFLUENCE_QUESTION.search(asked):
        return _answer('ambiguous',
                       'DBLP has no measure of influence. Ask for a ranking by something it records, such as publication counts or number of coauthors.',
                       code='influence_metric_required')
    return None


def _scope_answer(q: str) -> AssistantQueryResponse | None:
    lower = q.lower()
    limited = _missing_data_answer(q)
    if limited:
        return limited
    if any(term in lower for term in ('abstract', 'what method', 'which method', 'findings of', 'what did the paper', 'paper conclude', 'what is this paper about', 'what is the paper about', 'summarize this paper', 'summarize the paper')):
        return _answer('insufficient_evidence',
                       'Only title and bibliographic metadata are available here; a title does not establish a paper’s methods or findings.',
                       code='title_only_evidence')
    if any(term in lower for term in ('weather', 'stock price', 'restaurant', 'write code', 'medical advice', 'football score')):
        return _answer('outside_scope',
                       'This assistant answers questions about DBLP papers, authors, venues, publication counts, title-based discovery, and coauthorship.',
                       code='outside_approved_scope')
    return None


def _resolve_entity(kind: str, name: str) -> list[tools.Evidence]:
    found = tools.resolve_entity(kind, name)
    if not found and not name.endswith('.'):
        found = tools.resolve_entity(kind, name + '.')
    return found


def _resolve(kind: str, name: str) -> tuple[list[tools.Evidence], AssistantQueryResponse | None]:
    found = _resolve_entity(kind, name)
    if not found:
        return [], _answer('not_found', f'“{name}” was not found as an exact name in this DBLP dataset.',
                           calculations=[_zero_match_calculation(kind, name)],
                           code='exact_entity_not_found')
    if len(found) > 1:
        names = ', '.join(dict.fromkeys(item.row['name'] for item in found[:10]))
        return found, _answer('ambiguous',
                              f'Multiple DBLP {kind} records match. Select the intended record from {names}.',
                              sources=[_source(item) for item in found[:10]], code='multiple_exact_name_records')
    return found, None


def _comparison_kind(names: list[str]) -> tuple[str | None, AssistantQueryResponse | None]:
    """Find what two names have in common when the question does not say “authors” or “venues”."""
    first, second = ([kind for kind in ('author', 'venue') if _resolve_entity(kind, name)] for name in names)
    if not first and not second:
        return None, None
    if not first or not second:
        known, missing = (first, names[1]) if first else (second, names[0])
        return None, _resolve(known[0], missing)[1]
    shared = [kind for kind in first if kind in second]
    if len(shared) == 1:
        return shared[0], None
    if shared:
        return None, _answer('ambiguous',
                             'Both names exist as authors and as venues. Please add the word, as in '
                             f'“Compare authors {names[0]} and {names[1]}” or “Compare venues {names[0]} and {names[1]}”.',
                             code='comparison_kind_required')
    return None, _answer('outside_scope',
                         'One of these names is an author and the other is a venue. Only two authors or two venues can be compared.',
                         code='comparison_kinds_differ')


def _counted(count: int, noun: str) -> str:
    return f"{count:,} {noun}{'' if count == 1 else 's'}"


def _paper_count_answer(kind: str, found: tools.Evidence, year_from: int | None,
                        year_to: int | None, venue: tools.Evidence | None = None) -> AssistantQueryResponse:
    sources = [_source(found)]
    location = ''
    if venue is not None:
        sources.append(_source(venue))
        location = f" in {venue.row['name']}"
    evidence = tools.publication_count(kind, int(found.row[f'{kind}_id']), year_from, year_to,
                                       venue_id=int(venue.row['venue_id']) if venue else None)
    interval = _year_phrase(year_from, year_to)
    text = f"{found.row['name']} has {_counted(int(evidence.row['publication_count']), 'distinct DBLP publication')}{location}{interval}"
    text = text.removesuffix('.') + '.'
    if kind == 'author':
        text += ' Author names may group homonyms.'
    return _answer('answered', text, sources=sources, calculations=[_calculation(evidence)])


def _year_phrase(year_from: int | None, year_to: int | None) -> str:
    if year_from is not None and year_to is not None:
        return f' in {year_from}' if year_from == year_to else f' from {year_from} to {year_to}'
    if year_from is not None:
        return f' from {year_from} onward'
    if year_to is not None:
        return f' through {year_to}'
    return ''


def _corpus_count_answer(year_from: int | None, year_to: int | None,
                         paper_type: str | None = None) -> AssistantQueryResponse:
    evidence = tools.corpus_count(year_from, year_to, paper_type)
    count = int(evidence.row['publication_count'])
    interval = _year_phrase(year_from, year_to)
    noun = f'{paper_type} paper' if paper_type else 'publication record'
    scope = '' if paper_type else ' across stored publication types'
    return _answer('answered',
                   f"The active DBLP dataset contains {count:,} {noun}{'s' if count != 1 else ''}{interval}{scope}.",
                   calculations=[_calculation(evidence)])


def _ranking_answer(kind: str, question: str, year_from: int | None,
                    year_to: int | None, venue: tools.Evidence | None = None,
                    author: tools.Evidence | None = None) -> AssistantQueryResponse:
    # Only a count attached to the ranked noun can set the limit, never a year filter.
    match = re.search(r'\b([1-9]\d{0,2})\s+(?:(?:most\s+(?:prolific|productive)|largest|biggest|main)\s+)?'
                      r'(?:venues?|journals?|authors?|researchers?|topics?)\b', question, re.I)
    word_match = _RANKING_NUMBER_WORD.search(question)
    if match:
        requested = int(match.group(1))
    elif word_match:
        requested = _NUMBER_WORDS[(word_match.group(1) or word_match.group(2)).lower()]
    else:
        requested = 10
    limit = min(requested, 10)
    interval = _year_phrase(year_from, year_to)
    if kind == 'author':
        evidence = tools.author_ranking(limit, year_from, year_to,
                                        venue_id=int(venue.row['venue_id']) if venue else None)
        location = f" in {venue.row['name']}" if venue else ''
        label = f'Authors ranked by verified DBLP publication count{location}{interval} (name identity may be ambiguous)'
        unit = 'distinct publication'
    elif kind == 'topic':
        evidence = tools.topic_ranking(limit)
        label = 'Top topics by number of papers'
        unit = 'paper'
    else:
        evidence = tools.venue_ranking(limit, year_from, year_to,
                                       author_id=int(author.row['author_id']) if author else None)
        by_author = f" for {author.row['name']}" if author else ''
        note = ' (name identity may be ambiguous)' if author else ''
        label = f'Top venues by verified DBLP publication count{by_author}{interval}{note}'
        unit = 'publication'
    rows = evidence.row[kind + 's']
    if not rows:
        return _answer('insufficient_evidence', f'No {kind} ranking is available for those filters.', code='empty_result')
    if requested > limit:
        label += f' (showing at most {limit})'
    lines = [label + ':']
    for i, row in enumerate(rows, 1):
        count = int(row['publication_count'])
        name = row['topic_name'] if kind == 'topic' else row['name']
        lines.append(f"{i}. {name} — {count:,} {unit}{'' if count == 1 else 's'}")
    if kind == 'topic':
        lines.append('Topics are matched from words in paper titles, '
                     'because DBLP does not record topics.')
    sources = [_source(tools.Evidence(kind, row)) for row in rows]
    if venue:
        sources.append(_source(venue))
    if author:
        sources.append(_source(author))
    return _answer('answered', '\n'.join(lines), sources=sources,
                   calculations=[_calculation(evidence)])


def _years_joined(years: list[int]) -> str:
    if len(years) == 1:
        return str(years[0])
    return ', '.join(str(year) for year in years[:-1]) + f' and {years[-1]}'


def _most_papers_year_answer(subject: tools.Evidence | None, year_from: int | None,
                             year_to: int | None) -> AssistantQueryResponse:
    kind = subject.kind if subject else None
    entity_id = int(subject.row[f'{kind}_id']) if subject else None
    evidence = tools.publication_trend(year_from, year_to, kind, entity_id)
    rows = evidence.row['years']
    if not rows:
        return _answer('insufficient_evidence', 'No dated publication records match those filters.',
                       code='empty_result')
    highest = max(int(row['publication_count']) for row in rows)
    years = [int(row['year']) for row in rows if int(row['publication_count']) == highest]
    interval = _year_phrase(year_from, year_to)
    noun = _counted(highest, 'publication record')
    if subject:
        text = (f"The {'years' if len(years) > 1 else 'year'} in which {subject.row['name']} published "
                f"the most DBLP publication records{interval} {'are' if len(years) > 1 else 'is'} "
                f"{_years_joined(years)}, with {noun}{' each' if len(years) > 1 else ''}.")
        sources = [_source(subject)]
    else:
        text = (f"The {'years' if len(years) > 1 else 'year'} with the most DBLP publication records{interval} "
                f"{'are' if len(years) > 1 else 'is'} {_years_joined(years)}, "
                f"with {noun}{' each' if len(years) > 1 else ''}.")
        sources = None
    if kind == 'author':
        text += ' Author names may group homonyms.'
    return _answer('answered', text, sources=sources, calculations=[_calculation(evidence)])


def _collaborator_answer(name: str, *, count_only: bool = False,
                         limit: int = 10, year_from: int | None = None,
                         year_to: int | None = None) -> AssistantQueryResponse:
    found, error = _resolve('author', name)
    if error:
        return error
    author = found[0]
    if count_only:
        evidence = tools.coauthor_count(int(author.row['author_id']))
        count = _counted(int(evidence.row['coauthor_count']), 'distinct coauthor')
        return _answer('answered', f"{author.row['name']} has {count} in DBLP. Author names may group homonyms.",
                       sources=[_source(author)], calculations=[_calculation(evidence)])
    interval = _year_phrase(year_from, year_to)
    evidence = tools.author_collaborators(int(author.row['author_id']), limit,
                                          year_from=year_from, year_to=year_to)
    rows = evidence.row['collaborators']
    if not rows:
        return _answer('answered',
                       f"No shared DBLP publication records were found for {author.row['name']} and other resolved author records{interval}.",
                       sources=[_source(author)], calculations=[_calculation(evidence)])
    lines = [f"Authors with the most shared DBLP publication records with {author.row['name']}{interval}:"]
    for i, row in enumerate(rows, 1):
        count = int(row['shared_publications'])
        lines.append(f"{i}. {row['name']} — {count:,} shared publication{'' if count == 1 else 's'}")
    lines.append('Author names may group homonyms.')
    sources = [_source(author), *(_source(tools.Evidence('author', row)) for row in rows)]
    return _answer('answered', '\n'.join(lines), sources=sources, calculations=[_calculation(evidence)])


def _newest_papers_answer(subject: tools.Evidence, *, year_from: int | None = None,
                          year_to: int | None = None) -> AssistantQueryResponse:
    interval = _year_phrase(year_from, year_to)
    if subject.kind == 'venue':
        evidence = tools.newest_venue_publications(int(subject.row['venue_id']), year_from=year_from, year_to=year_to)
        preposition = 'in'
    else:
        evidence = tools.newest_author_publications(int(subject.row['author_id']))
        preposition = 'by'
    papers = evidence.row['publications']
    if not papers:
        return _answer('insufficient_evidence',
                       f"No dated DBLP publication record was found for {subject.row['name']}{interval}, so the newest papers cannot be listed.",
                       sources=[_source(subject)], calculations=[_calculation(evidence)],
                       code=f'no_dated_{subject.kind}_publications')
    sources = [_source(tools.Evidence('paper', paper)) for paper in papers]
    lines = [f"Newest DBLP papers {preposition} {subject.row['name']}{interval}, up to {evidence.filters['limit']} (records without a year are excluded):"]
    lines.extend(f"{i}. {source['title']} ({paper['year']})"
                 for i, (source, paper) in enumerate(zip(sources, papers), 1))
    lines.append('DBLP stores the year, not the order of publications within that year.')
    if subject.kind == 'author':
        lines[-1] += ' Author names may group homonyms.'
    return _answer('answered', '\n'.join(lines), sources=[_source(subject), *sources],
                   calculations=[_calculation(evidence)])


def _execute_interpreted_plan(plan: dict, question: str = '') -> AssistantQueryResponse | None:
    """Run only a validated local intent through existing bounded DBLP tools."""
    intent, slots = plan['intent'], plan['slots']
    year_from, year_to = slots.get('year_from'), slots.get('year_to')
    if intent == 'unsupported':
        return None
    if intent == 'paper_content_unavailable':
        return _answer('insufficient_evidence',
                       'Only titles and bibliographic metadata are available here; they do not establish a paper’s methods or findings.',
                       code='title_only_evidence')
    if intent in {'author_lookup', 'venue_lookup'}:
        kind = 'author' if intent == 'author_lookup' else 'venue'
        entity, error = _resolve(kind, slots[kind])
        if error:
            return error
        source = _source(entity[0])
        return _answer('answered', f"Found the DBLP {kind} record: {source['title']}.", sources=[source])
    if intent in {'author_publication_count', 'venue_publication_count'}:
        kind = 'author' if intent == 'author_publication_count' else 'venue'
        entity, error = _resolve(kind, slots[kind])
        if error:
            return error
        return _paper_count_answer(kind, entity[0], year_from, year_to)
    if intent == 'corpus_publication_count':
        return _corpus_count_answer(year_from, year_to)
    if intent in {'author_ranking', 'venue_ranking'}:
        kind = 'author' if intent == 'author_ranking' else 'venue'
        return _ranking_answer(kind, question, year_from, year_to)
    if intent == 'publication_trend':
        evidence = tools.publication_trend(year_from, year_to)
        rows = evidence.row['years']
        if not rows:
            return _answer('insufficient_evidence', 'No dated publication records match those filters.', code='empty_result')
        lines = [f"{row['year']}: {int(row['publication_count']):,}" for row in rows]
        return _answer('answered', 'DBLP publication counts by stored year (records without a year are excluded):\n' + '\n'.join(lines),
                       calculations=[_calculation(evidence)])
    if intent == 'author_latest_publication':
        authors, error = _resolve('author', slots['author'])
        if error:
            return error
        evidence = tools.latest_author_publications(int(authors[0].row['author_id']))
        papers = evidence.row['publications']
        if not papers:
            return _answer('insufficient_evidence',
                           f"No dated DBLP publication record was found for {authors[0].row['name']}, so a latest publication year cannot be determined.",
                           sources=[_source(authors[0])], calculations=[_calculation(evidence)], code='no_dated_author_publications')
        year = evidence.row['publication_year']
        if len(papers) == 1:
            text = f"The latest dated DBLP publication record I found for {authors[0].row['name']} is {papers[0]['title']} (stored publication year: {year})."
            sources = [_source(authors[0]), _source(tools.Evidence('paper', papers[0]))]
            return _answer('answered', text, sources=sources, calculations=[_calculation(evidence)])
        lines = '\n'.join(f"{i}. {paper['title']}" for i, paper in enumerate(papers, 1))
        text = (f"These DBLP records tie for {authors[0].row['name']}'s latest publication year ({year}):\n{lines}\n"
                'DBLP stores the year, not the order of publications within that year or when the work was done.')
        return _answer('ambiguous', text,
                       sources=[_source(authors[0]), *(_source(tools.Evidence('paper', paper)) for paper in papers)],
                       calculations=[_calculation(evidence)], code='latest_year_tie')
    if intent == 'coauthor_pair':
        resolved = []
        for name in (slots['author_a'], slots['author_b']):
            entity, error = _resolve('author', name)
            if error:
                return error
            resolved.append(entity[0])
        left_id, right_id = (int(item.row['author_id']) for item in resolved)
        if left_id == right_id:
            return _answer('insufficient_evidence',
                           f"Both names resolve to the same DBLP author record for {resolved[0].row['name']}, so two-author coauthorship cannot be established.",
                           sources=[_source(resolved[0])], code='same_author_record')
        evidence = tools.shared_publications(left_id, right_id)
        source_rows = [_source(item) for item in resolved]
        source_rows.extend(_source(tools.Evidence('paper', row)) for row in evidence.row['publications'])
        text = f"The matched author records share {_counted(int(evidence.row['shared_count']), 'distinct DBLP publication record')}. Author names may group homonyms."
        return _answer('answered', text, sources=source_rows, calculations=[_calculation(evidence)])
    if intent == 'collaborator_ranking':
        return _collaborator_answer(slots['author'])
    if intent == 'exact_title_lookup':
        found = tools.exact_title(slots['title'])
        if not found:
            return _answer('not_found', 'That exact title was not found in this DBLP dataset.',
                           calculations=[{'description': 'Exact stored-title lookup returned zero records',
                                          'filters': {'exact_title': slots['title']}, 'result': {'match_count': 0},
                                          'database_version': tools.database_version()}], code='exact_title_not_found')
        if len(found) > 1:
            return _answer('ambiguous', f"Multiple DBLP records have the exact title {found[0].row['title']}.",
                           sources=[_source(item) for item in found[:10]], code='duplicate_exact_title')
        source = _source(found[0])
        return _answer('answered', f"Found the DBLP record: {source['title']}.", sources=[source])
    if intent == 'paper_title_search':
        topic = slots['topic']
        if len(topic) < 2:
            return _answer('insufficient_evidence', 'Please provide a title-search topic between 2 and 500 characters.', code='invalid_title_search_query')
        year_filter = ({'year_from': year_from, 'year_to': year_to}
                       if year_from is not None or year_to is not None else None)
        evidence = tools.title_search(strip_year_filter(topic), 8, year_filter)
        rows = evidence.row['matches']
        if not rows:
            return _answer('insufficient_evidence',
                           'The title search returned no candidate records for that wording. This does not prove that no related work exists.',
                           calculations=[_calculation(evidence)], code='no_title_candidates')
        text = ('Candidate records retrieved from stored titles (title matches do not establish paper contents):\n' +
                '\n'.join(f"{i}. {row['title']} ({row['year'] if row['year'] is not None else 'year unavailable'})" for i, row in enumerate(rows, 1)))
        return _answer('answered', text, sources=[_source(tools.Evidence('paper', row)) for row in rows],
                       calculations=[_calculation(evidence)])
    return None


def _planned_sources(evidence: tools.Evidence) -> list[dict]:
    """Attach local links for entity rows returned by a generic query."""
    rows = []
    if isinstance(evidence.row, dict):
        rows = evidence.row.get('rows', evidence.row.get('matches', []))
    sources = []
    seen = set()
    for row in rows:
        candidates = []
        author_id, author_name = row.get('authors_author_id', row.get('author_id')), row.get('authors_name', row.get('name'))
        venue_id, venue_name = row.get('venues_venue_id'), row.get('venues_name')
        paper_id, paper_title = row.get('publications_publication_id', row.get('publication_id')), row.get('publications_title', row.get('title'))
        if author_id is not None and author_name:
            candidates.append(('author', author_id, author_name))
        if venue_id is not None and venue_name:
            candidates.append(('venue', venue_id, venue_name))
        if paper_id is not None and paper_title:
            candidates.append(('paper', paper_id, paper_title))
        for kind, raw_id, title in candidates:
            try:
                entity_id = int(raw_id)
            except (TypeError, ValueError):
                continue
            key = (kind, entity_id)
            if key in seen:
                continue
            seen.add(key)
            href = {'author': f'/authors/{entity_id}', 'venue': f'/venues/{entity_id}',
                    'paper': f'/papers/{entity_id}'}[kind]
            source = {'kind': kind, 'id': entity_id, 'title': str(title), 'href': href}
            if kind == 'author':
                source['detail'] = 'DBLP author-name record; same names may refer to different people.'
            elif kind == 'paper':
                db_key = row.get('publications_db_key', row.get('db_key'))
                year = row.get('publications_year', row.get('year'))
                detail = []
                if db_key:
                    detail.append(f'DBLP key {db_key}')
                if year is not None:
                    detail.append(f'year {year}')
                if detail:
                    source['detail'] = '; '.join(detail)
            sources.append(source)
            if len(sources) >= 20:
                return sources
    return sources


def _execute_planned_question(question: str, plan: dict) -> AssistantQueryResponse:
    if plan.get('mode') == 'title_search':
        year_filter, _ = parse_year_filter(question)
        evidence = tools.title_search(strip_year_filter(plan['search_query']),
                                      plan.get('limit', 8), year_filter)
        rows = evidence.row['matches']
    else:
        evidence = tools.planned_database_query(plan)
        rows = evidence.row['rows']
    answer = generate_grounded_answer(question, evidence.row)
    status = 'answered' if rows else 'insufficient_evidence'
    sources = _planned_sources(evidence)
    calculations = [_calculation(evidence)]
    if answer:
        response = _answer(status, answer, sources=sources, calculations=calculations,
                           code=None if rows else 'no_matching_records')
        if response.status != 'unavailable' or response.limitation_code != 'claim_validation_failed':
            return response
    if not rows:
        fallback = 'No DBLP records matched the interpreted query.'
    else:
        display_rows = rows
        if evidence.kind == 'title_search':
            display_rows = [{'title': row['title'], 'year': row['year'],
                             'publication_id': row['publication_id']}
                            for row in rows]
        fallback = 'DBLP query results:\n' + '\n'.join(
            f"{index}. " + '; '.join(f'{key}: {value}' for key, value in row.items())
            for index, row in enumerate(display_rows[:12], 1))
    return _answer(status, fallback, sources=sources, calculations=calculations,
                   code=None if rows else 'no_matching_records')


def _execute_query_uncached(req: AssistantQueryRequest):
    q = req.query.strip()
    limited = _scope_answer(q)
    if limited:
        return limited
    lower = q.lower()
    year_from, year_to = _year_bounds(q)
    if year_from is not None and year_to is not None and year_from > year_to:
        return _answer('insufficient_evidence',
                       'The requested year range is invalid; the starting year must not exceed the ending year.',
                       code='invalid_year_range')
    try:
        general = not _has_other_condition(q)
        ranking_count = rf'(?:(?:[1-9]\d{{0,2}}|{"|".join(_NUMBER_WORDS)})\s+)?'
        authors_in_venue = re.fullmatch(
            rf'(?:who\s+are\s+(?:the\s+)?)?'
            rf'(?:top\s+{ranking_count}|{ranking_count}most\s+(?:prolific|productive)\s+)'
            rf'(?:authors?|researchers?)\s+(?!{_YEAR_FILTER}[?!.]*$)(?:in|at)\s+(.+?)'
            rf'(?:\s+{_YEAR_FILTER}[?!.]*)?', q, re.I)
        if authors_in_venue:
            name = authors_in_venue.group(1).strip()
            # A question mark can belong to a venue name. Try the full name first.
            found, error = _resolve('venue', name.strip('“”"\''))
            if not found and name.endswith(('?', '!', '.')):
                found, error = _resolve('venue', name.rstrip('?!.').strip('“”"\''))
            if found:
                return error or _ranking_answer('author', q, year_from, year_to, venue=found[0])
            if not general:
                return error

        author_venues = (
            re.fullmatch(
                rf'(?:what\s+(?:are|were)\s+|show(?:\s+me)?\s+|list\s+)?(?:the\s+)?'
                rf'(?:top\s+{ranking_count}|main\s+|{ranking_count}(?:top|main|largest|biggest)\s+)?'
                rf'(?:venues?|journals?)\s+(?:of|for)\s+(?!{_YEAR_FILTER}[?!.]*$)(?!(?:19|20)\d{{2}}[?!.]*$)(.+?)'
                rf'(?:\s+{_YEAR_FILTER})?[?!.]*', q, re.I)
            or re.fullmatch(
                rf'(?:in\s+)?(?:which|what)\s+(?:{ranking_count})?(?:venues?|journals?)\s+'
                rf'(?:does|do|did|has|have)\s+(.+?)\s+(?:publish|published|appear)(?:\s+in)?'
                rf'(?:\s+{_YEAR_FILTER})?[?!.]*', q, re.I)
            or re.fullmatch(
                rf"(?:what\s+(?:are|were)\s+|show(?:\s+me)?\s+|list\s+)?(.+?)(?:[’']s|[’'](?=\s))\s+"
                rf'(?:top\s+{ranking_count}|main\s+|{ranking_count}(?:top|main)\s+)?'
                rf'(?:venues?|journals?)(?:\s+{_YEAR_FILTER})?[?!.]*', q, re.I)
        )
        if author_venues:
            name = author_venues.group(1).strip()
            found, error = _resolve('author', name.strip('“”"\''))
            if not found and name.endswith(('?', '!', '.')):
                found, error = _resolve('author', name.rstrip('?!.').strip('“”"\''))
            if found:
                return error or _ranking_answer('venue', q, year_from, year_to, author=found[0])
            # "Which venues have the most papers published?" names no author.
            if not general:
                return error

        # Topic counts are the stored totals from the Topics page, with no
        # year filter, so a year in the question must not be dropped here.
        # "Topic" is not a general word: "Top venues by topic" must not lose its condition.
        if (year_from is None and year_to is None
                and re.search(r'\b(?:top|rank(?:ing|ed)?|most|largest|biggest)\b.*\btopics?\b|\btopics?\b.*\bmost\s+(?:papers|publications)', lower)
                and not re.search(r'\b(?:venues?|journals?|authors?|researchers?|year)\b', lower)
                and not _has_other_condition(re.sub(r'\btopics?\b', 'venues', q, flags=re.I))):
            return _ranking_answer('topic', q, year_from, year_to)

        if general and re.search(r'\b(?:top|rank(?:ing|ed)?|most|largest|biggest)\b.*\b(?:venues?|journals?)\b|\b(?:venues?|journals?)\b.*\bmost\s+(?:papers|publications)', lower):
            return _ranking_answer('venue', q, year_from, year_to)

        if general and re.search(r'\b(?:top|rank(?:ing|ed)?|most (?:prolific|productive))\b.*\b(?:authors?|researchers?)\b|\b(?:(?:authors?|researchers?)\b.*|who\s+(?:has|have)\s+(?:the\s+)?)\bmost\s+(?:papers|publications)', lower):
            return _ranking_answer('author', q, year_from, year_to)

        # Annual trends accept either wording, on either side of the subject.
        annual = r'(?:per|each)\s+year'
        trend_subject = re.fullmatch(
            rf'how many (?:papers|publications) (?:did|does) (.+?) publish {annual}' + _YEAR_PHRASE + r'[?!.]*', q, re.I)
        if not trend_subject:
            trend_subject = re.fullmatch(
                rf'how many (?:papers|publications) {annual} (?:did|does) (.+?) publish' + _YEAR_PHRASE + r'[?!.]*', q, re.I)
        corpus_trend = re.fullmatch(
            rf'how many (?:papers|publications) (?:were|are) published {annual}' + _YEAR_PHRASE + r'[?!.]*', q, re.I)
        if corpus_trend or trend_subject or re.search(rf'\b(?:publication|publishing|paper)\s+trend|\b(?:publications?|papers?)\s+{annual}', lower):
            subject = None
            subject_match = trend_subject or re.search(
                rf'\b(?:trend|{annual})s?\s+(?:for|of|in|at|by)\s+(?!(?:19|20)\d{{2}}\b)(.+?)'
                + _YEAR_PHRASE + r'[?!.]*\s*$', q, re.I)
            if subject_match and _has_other_condition(subject_match.group(1)):
                name = subject_match.group(1).strip().strip('“”"\'')
                kind = 'venue' if _resolve_entity('venue', name) else 'author'
                found, error = _resolve(kind, name)
                if error:
                    return error
                subject = found[0]
            elif not corpus_trend and _has_other_condition(re.sub(r'\beach\s+year\b', 'per year', q, flags=re.I)):
                return _answer('outside_scope',
                               'A trend can be shown for all of DBLP, or for one venue or author, as in “publication trend for VLDB”.',
                               code='trend_subject_not_understood')
            evidence = (tools.publication_trend(year_from, year_to, kind, int(subject.row[f'{kind}_id'])) if subject
                        else tools.publication_trend(year_from, year_to))
            rows = evidence.row['years']
            if not rows:
                return _answer('insufficient_evidence', 'No dated publication records match those filters.', code='empty_result')
            lines = [f"{row['year']}: {int(row['publication_count']):,}" for row in rows]
            label = f"DBLP publication counts of {subject.row['name']} by stored year" if subject else 'DBLP publication counts by stored year'
            return _answer('answered', label + ' (records without a year are excluded):\n' + '\n'.join(lines),
                           sources=[_source(subject)] if subject else None,
                           calculations=[_calculation(evidence)])

        most_year = re.fullmatch(
            r'\s*(?:in\s+|during\s+)?(?:which|what)\s+year\s+'
            r'(?:(?:did\s+(?P<subject>.+?)\s+(?:publish|have)|had|has|saw|has\s+seen)\s+'
            r'(?:the\s+)?most\s+(?:papers?|publications?)'
            r'|were\s+the\s+most\s+(?:papers|publications)\s+published)'
            + _YEAR_PHRASE + r'[?!.]*\s*$', q, re.I)
        if most_year:
            subject = None
            if most_year['subject']:
                name = most_year['subject'].strip().strip('“”"\'')
                kind = 'venue' if _resolve_entity('venue', name) else 'author'
                found, error = _resolve(kind, name)
                if error:
                    return error
                subject = found[0]
            return _most_papers_year_answer(subject, year_from, year_to)

        topic_match = re.search(r'\btitle[- ]based project classification\s*(?:for\s+)?(?:topic\s+)?[:=]?\s*[\"“]?(.+?)[\"”]?[?!.]*$', q, re.I)
        if topic_match:
            topic_name = topic_match.group(1).strip().strip('“”\"\'')
            topics = tools.title_classification(topic_name, year_from, year_to)
            if not topics:
                return _answer('not_found', f'“{topic_name}” was not found as an exact title-based project classification.',
                               calculations=[_zero_match_calculation('topic classification', topic_name)],
                               code='exact_topic_not_found')
            if len(topics) > 1:
                return _answer('ambiguous', f'Multiple project classification records have the exact name {topic_name}; specify the intended topic.',
                               sources=[_source(tools.Evidence('topic', {'topic_id': t.row['topic_id'], 'topic_name': t.row['topic_name']})) for t in topics],
                               code='multiple_exact_topics')
            evidence = topics[0]
            row = evidence.row
            topic_source = _source(tools.Evidence('topic', row))
            samples = [_source(tools.Evidence('paper', item)) for item in row['sample_publications']]
            text = (f"Under the {evidence.filters['classification_label']}, {row['topic_name']} "
                    f"matches {int(row['publication_count']):,} distinct publication titles. "
                    "This is a keyword match against titles, not a DBLP topic label or evidence of paper contents.")
            return _answer('answered', text, sources=[topic_source, *samples],
                           calculations=[_calculation(evidence)])

        exact_paper = re.search(r'\b(?:paper|publication)\s+(?:titled|called)\s+[\"“](.+?)[\"”]\s*\??$', q, re.I)
        if exact_paper:
            found = tools.exact_title(exact_paper.group(1))
            if not found:
                return _answer('not_found', 'That exact title was not found in this DBLP dataset.',
                               calculations=[{'description': 'Exact stored-title lookup returned zero records',
                                              'filters': {'exact_title': exact_paper.group(1),
                                                          'comparison': 'lower(trim(title))=lower(trim(bound_value))'},
                                              'result': {'match_count': 0},
                                              'database_version': tools.database_version()}],
                               code='exact_title_not_found')
            if len(found) > 1:
                return _answer('ambiguous', f'Multiple DBLP records have the exact title {found[0].row["title"]}.',
                               sources=[_source(item) for item in found[:10]], code='duplicate_exact_title')
            source = _source(found[0])
            return _answer('answered', f"Found the DBLP record: {source['title']}.", sources=[source])

        papers_in_match = re.fullmatch(
            r'(?:(?:what are|show(?: me)?|list|find)\s+)?(?:the\s+)?'
            r'(?:latest|newest)\s+(?:papers|publications)\s+in\s+(.+?)' + _YEAR_PHRASE + r'[?!.]*', q, re.I)
        if papers_in_match:
            venues, error = _resolve('venue', papers_in_match.group(1).strip('"“” '))
            # A leading year can be part of the venue name, e.g. 2005 Workshop.
            start, end = _year_bounds(q[papers_in_match.end(1):])
            return error or _newest_papers_answer(venues[0], year_from=start, year_to=end)

        oldest_match = re.fullmatch(
            r'(?:(?:what (?:is|are)|show|list)\s+)?(?:the\s+)?(?:first|oldest)\s+'
            r'(?:paper|publication)(s)?\s+by\s+(.+?)[?!.]*', q, re.I)
        if oldest_match:
            authors, error = _resolve('author', oldest_match.group(2).strip('"“” '))
            if error:
                return error
            author = authors[0]
            first_year_only = not oldest_match.group(1)
            evidence = tools.oldest_author_publications(int(author.row['author_id']), first_year_only=first_year_only)
            papers = evidence.row['publications']
            if not papers:
                return _answer('insufficient_evidence',
                               f"No dated DBLP publication record was found for {author.row['name']}.",
                               sources=[_source(author)], calculations=[_calculation(evidence)],
                               code='no_dated_author_publications')
            label = 'Papers in the earliest recorded year' if first_year_only else 'Oldest DBLP papers'
            lines = [f"{label} by {author.row['name']}, up to ten (records without a year are excluded):"]
            sources = [_source(author)]
            for i, paper in enumerate(papers, 1):
                source = _source(tools.Evidence('paper', paper))
                sources.append(source)
                lines.append(f"{i}. {source['title']} ({paper['year']})")
            lines.append('DBLP stores the year, not the order within it. Author names may group homonyms.')
            return _answer('answered', '\n'.join(lines), sources=sources, calculations=[_calculation(evidence)])

        papers_by_match = re.search(
            r"^\s*(?:(?:what\s+(?:is|are)|what['’]s|tell\s+me|show(?:\s+me)?|list|find)\s+)?(?:the\s+)?"
            r"(?:last|latest|newest|(?:most\s+)?recent)\s+(?:paper|publication)(?P<list>s)?"
            r"\s+by\s+(?P<author>.+?)[?!.]*\s*$", q, re.I)
        latest_paper_match = papers_by_match or re.search(
            r"^\s*(?:what\s+is|what's|tell\s+me)\s+(?!the\s+(?:last|latest|newest|most)\s)(?P<author>.+?)(?:'s)?\s+"
            r"(?:last|latest|newest|most\s+recent)\s+"
            r"(?:(?:worked|working)\s+on\s+)?(?:paper|publication)"
            r"(?:'s)?(?:\s+title)?\s*[?!.]*\s*$", q, re.I)
        if latest_paper_match:
            author_name = re.sub(r"['’]s$", '', latest_paper_match['author'].strip()).strip('"“” ')
            authors, error = _resolve('author', author_name)
            if error:
                return error
            if papers_by_match and papers_by_match['list']:
                return _newest_papers_answer(authors[0])
            author_source = _source(authors[0])
            evidence = tools.latest_author_publications(int(authors[0].row['author_id']))
            papers = evidence.row['publications']
            if not papers:
                return _answer(
                    'insufficient_evidence',
                    f"No dated DBLP publication record was found for {author_source['title']}, so a latest publication year cannot be determined.",
                    sources=[author_source], calculations=[_calculation(evidence)],
                    code='no_dated_author_publications')
            year = evidence.row['publication_year']
            if len(papers) == 1:
                paper = papers[0]
                text = (f"The latest dated DBLP publication record I found for {author_source['title']} is "
                        f"{paper['title']} (stored publication year: {year}).")
                return _answer('answered', text,
                               sources=[author_source, _source(tools.Evidence('paper', paper))],
                               calculations=[_calculation(evidence)])
            lines = '\n'.join(f"{i}. {paper['title']}" for i, paper in enumerate(papers, 1))
            text = (f"These DBLP records tie for {author_source['title']}'s latest publication year ({year}):\n"
                    f"{lines}\nDBLP stores the year, not the order of publications within that year or when the work was done.")
            return _answer('ambiguous', text,
                           sources=[author_source, *(_source(tools.Evidence('paper', paper)) for paper in papers)],
                           calculations=[_calculation(evidence)], code='latest_year_tie')

        paper_search = re.search(
            r'^\s*(?:(?:find|search(?:\s+for)?|discover|show|list|recommend)\s+'
            r'(?:me\s+)?(?:some\s+)?(?:research\s+)?(?:papers?|publications?)\s+'
            r'(?:about|on|related\s+to|regarding)|'
            r'(?:papers?|publications?)\s+(?:about|on|related\s+to|regarding))\s+'
            r'\s*["“]?(.+?)["”]?[?!.]*\s*$', q, re.I)
        if paper_search:
            topic_query = paper_search.group(1).strip().strip('“”"\' ')
            if len(topic_query) < 2 or len(topic_query) > 500:
                return _answer('insufficient_evidence',
                               'Please provide a title-search topic between 2 and 500 characters.',
                               code='invalid_title_search_query')
            year_filter, _ = parse_year_filter(q)
            evidence = tools.title_search(strip_year_filter(topic_query), 8, year_filter)
            rows = evidence.row['matches']
            if not rows:
                return _answer(
                    'insufficient_evidence',
                    'The title search returned no candidate records for that wording. This does not prove that no related work exists.',
                    calculations=[_calculation(evidence)], code='no_title_candidates')
            text = ('Candidate records retrieved from stored titles (title matches do not establish paper contents):\n' +
                    '\n'.join(f"{i}. {row['title']} ({row['year'] if row['year'] is not None else 'year unavailable'})"
                              for i, row in enumerate(rows, 1)))
            return _answer('answered', text,
                           sources=[_source(tools.Evidence('paper', row)) for row in rows],
                           calculations=[_calculation(evidence)])

        # Require a shared action: a single venue name can also contain "and".
        pair_match = re.search(
            r'^\s*(?:(?:how\s+many\s+(?:papers|publications)\s+)?(?:did|have)\s+)?'
            r'(.+?)\s+(?:and|&)\s+(.+?)\s+'
            r'(?:co-?author(?:ed)?|(?:publish(?:ed)?|write|written)(?:\s+papers)?\s+together)'
            r'(?:\s+(?:(?:any|a)\s+)?(?:papers?|publications?))?' + _YEAR_PHRASE + r'[?!.]*\s*$', q, re.I)
        if not pair_match:
            pair_match = re.fullmatch(
                r'\s*(?:(?:papers|publications)\s+shared\s+by|shared\s+(?:papers|publications)\s+of)\s+'
                r'(.+?)\s+(?:and|&)\s+(.+?)' + _YEAR_PHRASE + r'[?!.]*\s*', q, re.I)
        if not pair_match:
            pair_match = re.fullmatch(
                r'\s*how\s+many\s+(?:papers|publications)\s+(?:does|did)\s+'
                r'(.+?)\s+(?:have|write)\s+with\s+(.+?)' + _YEAR_PHRASE + r'[?!.]*\s*', q, re.I)
        if pair_match:
            names = [part.strip().strip('“”\"\'') for part in pair_match.groups()]
            resolved = []
            for name in names:
                found, error = _resolve('author', name)
                if error:
                    return error
                resolved.append(found[0])
            left_id = int(resolved[0].row['author_id'])
            right_id = int(resolved[1].row['author_id'])
            if left_id == right_id:
                return _answer('insufficient_evidence',
                               f'Both names resolve to the same DBLP author record for {resolved[0].row["name"]}, so two-author coauthorship cannot be established.',
                               sources=[_source(resolved[0])], code='same_author_record')
            evidence = tools.shared_publications(left_id, right_id, year_from=year_from, year_to=year_to)
            rows = evidence.row['publications']
            count = evidence.row['shared_count']
            source_rows = [_source(item) for item in resolved]
            source_rows.extend(_source(tools.Evidence('paper', row)) for row in rows)
            text = (f"The matched author records share {_counted(int(count), 'distinct DBLP publication record')}"
                    f"{_year_phrase(year_from, year_to)}. Author names may group homonyms.")
            return _answer('answered', text, sources=source_rows,
                           calculations=[_calculation(evidence)])

        venue_count = re.fullmatch(
            r'(?:how many venues has (.+?) published in|in how many venues did (.+?) publish)[?!.]*', q, re.I)
        if venue_count:
            name = venue_count.group(1) or venue_count.group(2)
            authors, error = _resolve('author', name.strip('“”" '))
            if error:
                return error
            author = authors[0]
            evidence = tools.author_venue_count(int(author.row['author_id']))
            count = _counted(int(evidence.row['venue_count']), 'distinct venue')
            return _answer('answered', f"{author.row['name']} has published in {count} in DBLP. "
                           "Author names may group homonyms.",
                           sources=[_source(author)], calculations=[_calculation(evidence)])

        count_match = re.fullmatch(
            r'\s*how\s+many\s+(?:co-?authors|collaborators)\s+does\s+(.+?)\s+have[?!.]*\s*', q, re.I)
        if count_match:
            name = count_match.group(1).strip().strip('“”"\'')
            return _collaborator_answer(name, count_only=True)

        list_size = r'[1-9]\d{0,2}|' + '|'.join(_NUMBER_WORDS)
        collaborator_match = re.search(
            r'^\s*(?:who\s+(?:has\s+)?(?:coauthored|collaborated|worked)\s+with\s+|'
            r'(?:(?:who\s+are|show(?:\s+me)?|list)\s+)?(?:the\s+)?'
            rf'(?:(?:top|closest)(?:\s+(?P<count>{list_size}))?\s+'
            rf'|(?P<before_closest>{list_size})\s+closest\s+)?'
            r'(?:co-?authors|collaborators)\s+of\s+)(?P<author>.+?)' + _YEAR_PHRASE + r'[?!.]*\s*$', q, re.I)
        if not collaborator_match:
            collaborator_match = re.search(
                r'^\s*who\s+did\s+(?P<author>.+?)\s+write\s+with' + _YEAR_PHRASE + r'[?!.]*\s*$', q, re.I)
        if collaborator_match:
            name = collaborator_match.group('author').strip().strip('“”"\'')
            groups = collaborator_match.groupdict()
            count = groups.get('count') or groups.get('before_closest')
            limit = (int(count) if count.isdigit() else _NUMBER_WORDS[count.lower()]) if count else 10
            start, end = _year_bounds(q[collaborator_match.end('author'):])
            return _collaborator_answer(name, limit=min(limit, 10), year_from=start, year_to=end)

        compare_match = re.search(
            r'^\s*compare\s+(?:(authors?|researchers?|venues?)\s+)?(.+?)\s+(?:vs\.?|and)\s+(.+?)'
            + _YEAR_PHRASE + r'[?!.]*\s*$', q, re.I)
        kind = None
        if compare_match:
            names = [part.strip().strip('“”\"\'') for part in (compare_match.group(2), compare_match.group(3))]
            if compare_match.group(1):
                kind = 'venue' if compare_match.group(1).lower().startswith('venue') else 'author'
            else:
                kind, error = _comparison_kind(names)
                if error:
                    return error
        if kind:
            year_from, year_to = _year_bounds(q[compare_match.end(3):])
            entities = []
            for name in names:
                found, error = _resolve(kind, name)
                if error:
                    return error
                entities.append(found[0])
            key = 'author_id' if kind == 'author' else 'venue_id'
            counts = [tools.publication_count(kind, int(item.row[key]), year_from, year_to)
                      for item in entities]
            labels = [item.row['name'] for item in entities]
            filters = {'entity_ids': [int(item.row[key]) for item in entities]}
            if year_from is not None:
                filters['year_from_inclusive'] = year_from
            if year_to is not None:
                filters['year_to_inclusive'] = year_to
            calc = {'description': counts[0].calculation,
                    'filters': filters, 'database_version': tools.database_version(),
                    'result': {'counts': [int(count.row['publication_count']) for count in counts]}}
            return _answer('answered',
                           f"{labels[0]}: {_counted(int(counts[0].row['publication_count']), 'distinct publication')}; "
                           f"{labels[1]}: {_counted(int(counts[1].row['publication_count']), 'distinct publication')}.",
                           sources=[_source(item) for item in entities], calculations=[calc])

        author_question = re.sub(
            r'^\s*(?:(?:please\s+)?(?:can|could|would)\s+you\s+)?'
            r'(?:(?:please\s+)?(?:tell|show)\s+me\s+|'
            r'(?:i\s+(?:would\s+like|want)\s+to\s+know\s+))', '', q, flags=re.I)
        dataset = r'(?:(?:the|this)\s+)?(?:(?:dblp\s+)?(?:database|dataset|corpus)|dblp)'
        entity_match = re.fullmatch(
            r'how\s+many\s+(?:dblp\s+)?(authors|researchers|venues|topics)'
            r'(?:\s+does\s+' + dataset + r'\s+(?:have|contain)|'
            r'(?:\s+are(?:\s+(?:there|stored))?)?(?:\s+in\s+' + dataset + r')?)'
            r'[?!.]*', author_question, re.I)
        if entity_match and entity_match.group(1).lower() == 'topics':
            evidence = tools.entity_count('topic')
            count = int(evidence.row['topic_count'])
            return _answer('answered',
                           f"The project defines {_counted(count, 'topic')} based on words in paper titles. "
                           "DBLP does not record topics.",
                           calculations=[_calculation(evidence)])
        if entity_match:
            kind = 'venue' if entity_match.group(1).lower() == 'venues' else 'author'
            evidence = tools.entity_count(kind)
            count = int(evidence.row[f'{kind}_count'])
            return _answer('answered',
                           f"The active DBLP dataset contains {_counted(count, kind + ' record')}.",
                           calculations=[_calculation(evidence)])

        corpus_match = re.fullmatch(
            r'how\s+many\s+(?:dblp\s+)?(?:(conference|journal)\s+)?(?:papers|publications)'
            r'(?:\s+does\s+' + dataset + r'\s+(?:have|contain)|'
            r'(?:\s+(?:are|were)(?:\s+(?:there|published|stored))?)?(?:\s+in\s+' + dataset + r')?)'
            + _YEAR_PHRASE + r'[?!.]*', author_question, re.I)
        if corpus_match:
            paper_type = corpus_match.group(1)
            return _corpus_count_answer(year_from, year_to, paper_type.lower() if paper_type else None)

        author_match = re.search(
            r'^\s*(?:how\s+(?:many|much)\s+(?:papers|publications)\s+'
            r'(?:by\s+|(?:does|do|did)\s+|(?:has|have)\s+)?|'
            r'(?:number|count)\s+of\s+(?:papers|publications)\s+(?:for|by|of)\s+|'
            r'(?:papers|publications)\s+by\s+|author\s*:\s*|'
            r'find author\s+|look up author\s+)(.+?)'
            r'(?:\s+(?:(?:have|has)(?:\s+(?:published|written|authored))?|'
            r'published|publish(?:es|ed)?|write|writes|wrote|written|authored))?'
            + _YEAR_PHRASE + r'[?!.]*\s*$', author_question, re.I)
        if not author_match:
            author_match = re.search(
                r'^\s*(?:(?:what\s+is|what\x27s)\s+|(?:show|give\s+me)\s+)'
                r'(.+?)(?:[’\x27]s)?\s+(?:paper|publication)\s+'
                r'(?:count|total|number)[?!.]*\s*$', author_question, re.I)
        if author_match and author_match.group(1).strip().casefold() in {
                'all', 'corpus', 'database', 'dataset', 'dblp',
                'the corpus', 'the database', 'the dataset', 'the dblp dataset',
                'this corpus', 'this database', 'this dataset', 'are stored',
                'are there', 'stored'}:
            author_match = None
        if author_match:
            name = author_match.group(1).strip().strip('“”\"\'')
            # The outer match has already removed a possible trailing year or decade.
            prefix = author_question[:author_match.start(1)]
            # Only a perfect-tense question permits "published" here; otherwise
            # passive venue questions ("were published in ...") would look like authors.
            verb = (r'(?:publish(?:ed)?|have)' if re.search(r'\b(?:has|have)\s*$', prefix, re.I)
                    else r'(?:publish|have)')
            author_venue = re.fullmatch(
                rf'(.+?)\s+{verb}\s+(?:({_YEAR_FILTER})\s+)?in\s+(.+)', name, re.I)
            if not author_venue and re.search(r'\b(?:papers|publications)\s+by\s*$', prefix, re.I):
                author_venue = re.fullmatch(
                    rf'(.+?)\s+(?:({_YEAR_FILTER})\s+)?in\s+(.+)', name, re.I)
                if author_venue:
                    # A verb-less phrase may contain an exact author name with "in".
                    found, error = _resolve('author', name)
                    if found:
                        return error or _paper_count_answer('author', found[0], year_from, year_to)
            if author_venue:
                authors, error = _resolve('author', author_venue.group(1))
                if error:
                    return error
                period = author_venue.group(2)
                venue_name = author_venue.group(3)
                trailing = author_question[author_match.end(1):].strip().rstrip('?!.')
                if trailing:
                    # A venue can itself end in a year phrase. Prefer the complete
                    # exact name; a leading filter already fixes the period.
                    venues, error = _resolve('venue', f'{venue_name} {trailing}')
                    if not venues and period is None:
                        venues, error = _resolve('venue', venue_name)
                        period = trailing
                else:
                    venues, error = _resolve('venue', venue_name)
                if error:
                    return error
                year_from, year_to = _year_bounds(period or '')
                return _paper_count_answer('author', authors[0], year_from, year_to, venues[0])

            # "How many papers in VLDB" names a place, and "did VLDB publish" can mean a venue too.
            place = re.match(r'^(?:(?:are|were)\s+(?:there\s+|published\s+)?)?'
                             rf'(?:({_YEAR_FILTER})\s+)?(?:in|at)\s+', name, re.I)
            if place:
                # In "in 2005 Workshop", 2005 is part of the venue name. Only use dates outside it.
                period = place.group(1) or author_question[author_match.end(1):]
                year_from, year_to = _year_bounds(period)
                venues, error = _resolve('venue', name[place.end():])
                return error or _paper_count_answer('venue', venues[0], year_from, year_to)

            kind = 'author'
            found, error = _resolve(kind, name)
            if error and error.status == 'not_found':
                venues, venue_error = _resolve('venue', name)
                if venues:
                    kind, found, error = 'venue', venues, venue_error
            return error or _paper_count_answer(kind, found[0], year_from, year_to)

        venue_match = re.search(r'\b(?:how many (?:papers|publications) (?:are )?(?:in|at) |venue\s*:\s*|find venue\s+|look up venue\s+)(.+?)' + _YEAR_PHRASE + r'[?!.]*$', q, re.I)
        if venue_match:
            name = venue_match.group(1).strip().strip('“”\"\'')
            found, error = _resolve('venue', name)
            if error:
                return error
            return _paper_count_answer('venue', found[0], year_from, year_to)

        if re.search(r'\b(?:total|count)\s+(?:of\s+)?(?:all\s+)?(?:dblp\s+)?(?:publications|papers)\b', lower):
            return _corpus_count_answer(year_from, year_to)

        try:
            database_plan = interpret_database_question(q)
            if database_plan is not None:
                return _execute_planned_question(q, database_plan)
        except tools.ToolFailure:
            raise
        except Exception as exc:
            logger.warning('Assistant generic query planning failed category=%s', type(exc).__name__)

        try:
            plan = interpret_question(q)
            if plan is not None:
                year_filter, _ = parse_year_filter(q)
                if year_filter:
                    plan['slots']['year_from'] = year_filter.get('year_from')
                    plan['slots']['year_to'] = year_filter.get('year_to')
                interpreted = _execute_interpreted_plan(plan, q)
                if interpreted is not None:
                    return interpreted
        except Exception as exc:
            logger.warning('Assistant local interpretation failed category=%s', type(exc).__name__)
        return _answer('outside_scope',
                       'I could not map that question to a supported DBLP lookup or calculation. Supported requests include exact author/venue lookup, publication counts, venue rankings, publication trends, and exact-title lookup.',
                       code='no_supported_route')
    except tools.ToolFailure as exc:
        request_id = str(uuid4())
        logger.warning('Assistant tool unavailable request_id=%s category=%s', request_id, type(exc).__name__)
        return _answer('unavailable', 'The DBLP evidence service could not complete this request. Please retry.',
                       code='evidence_tool_unavailable', request_id=request_id)


@router.post("/query", response_model=AssistantQueryResponse)
def execute_query(req: AssistantQueryRequest):
    request_id = str(uuid4())
    started = time.perf_counter()
    limited = _missing_data_answer(req.query.strip())
    if limited:
        response = limited.model_copy(update={'request_id': request_id})
        logger.info('Assistant request complete request_id=%s elapsed_ms=%.1f status=%s category=%s',
                    request_id, (time.perf_counter() - started) * 1000, response.status, response.limitation_code)
        return response
    # The local agentic RAG is the primary assistant. Keep the bounded legacy
    # interpreter as an offline fallback for machines without the configured model.
    if is_ollama_ready(DEFAULT_MODEL):
        try:
            response = ask_agentic_rag(req.query.strip(), request_id=request_id)
            logger.info('Assistant request complete request_id=%s elapsed_ms=%.1f status=%s engine=agentic_rag',
                        request_id, (time.perf_counter() - started) * 1000, response.status)
            return response
        except Exception as exc:
            logger.warning('Agentic RAG failed request_id=%s category=%s; using legacy fallback',
                           request_id, type(exc).__name__)
    key = _cache_key(req.query)
    cached = _cached_answer(key)
    cache_hit = cached is not None
    try:
        if cached is None:
            token = tools._REQUEST_ID.set(request_id)
            try:
                response = _execute_query_uncached(req)
            finally:
                tools._REQUEST_ID.reset(token)
        else:
            response = cached
        if response.status != 'unavailable' and not cache_hit:
            _remember_answer(key, response)
        response = response.model_copy(update={'request_id': request_id}, deep=True)
        logger.info('Assistant request complete request_id=%s elapsed_ms=%.1f cache_hit=%s status=%s category=%s',
                    request_id, (time.perf_counter() - started) * 1000,
                    cache_hit, response.status, response.limitation_code or response.status)
        return response
    except Exception as exc:
        logger.error('Assistant request failed request_id=%s elapsed_ms=%.1f cache_hit=%s category=%s',
                     request_id, (time.perf_counter() - started) * 1000,
                     cache_hit, type(exc).__name__)
        raise


def _stream_fixed_answer(response: AssistantQueryResponse, request_id: str):
    """Send an answer that needs no model through the same events as a streamed one."""
    for event in (
        {'type': 'init', 'request_id': request_id, 'status': response.status, 'sources': [],
         'calculations': [], 'is_all_papers': False, 'export_query': None},
        {'type': 'token', 'token': response.answer},
        {'type': 'done'},
    ):
        yield f"data: {json.dumps(event)}\n\n"


@router.post("/query/stream")
def execute_query_stream(req: AssistantQueryRequest):
    request_id = str(uuid4())
    limited = _missing_data_answer(req.query.strip())
    events = (_stream_fixed_answer(limited, request_id) if limited
              else stream_agentic_rag(req.query.strip(), request_id=request_id))
    return StreamingResponse(
        events,
        media_type="text/event-stream"
    )


def _export_response(query: str | None, publication_ids: list[int] | None, limit: int,
                     export_format: str) -> StreamingResponse:
    stream, media_type, filename = build_export(query, publication_ids, limit, export_format)
    return StreamingResponse(
        stream,
        media_type=media_type,
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "Access-Control-Expose-Headers": "Content-Disposition",
        }
    )


@router.post("/export-excel")
def export_papers_excel_post(req: AssistantExportRequest):
    return _export_response(req.query, req.publication_ids, req.limit, export_format=req.format or "xlsx")


@router.get("/export-excel")
def export_papers_excel_get(query: str = "", limit: int = Query(150, ge=1, le=500), format: str = "xlsx"):
    return _export_response(query, None, limit, export_format=format)


@router.get("/export-csv")
def export_papers_csv_get(query: str = "", limit: int = Query(150, ge=1, le=500)):
    return _export_response(query, None, limit, export_format="csv")


@router.post("/export-catalog")
def export_papers_catalog_post(req: AssistantExportRequest):
    return _export_response(req.query, req.publication_ids, req.limit, export_format=req.format or "xlsx")


@router.get("/export-catalog")
def export_papers_catalog_get(query: str = "", limit: int = Query(150, ge=1, le=500), format: str = "xlsx"):
    return _export_response(query, None, limit, export_format=format)

