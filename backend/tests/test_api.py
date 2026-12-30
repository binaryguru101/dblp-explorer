"""API regression tests on an isolated, deterministic DuckDB fixture."""
import os
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from datetime import date
from unittest import TestCase, main
from unittest.mock import patch
from urllib.parse import quote, urlencode
import duckdb
from fastapi.testclient import TestClient
from backend.app.main import app
from backend.app.routes.assistant import _answer_cache, _execute_interpreted_plan
from backend.app.services import agentic_rag
from backend.app.services import assistant_tools as tools
from backend.app.services.analytics import completed_year
from backend.app.services.duckdb import clear_cache, query


class ApplicationLifespan(TestCase):
    def test_local_retrieval_closes_only_on_shutdown(self):
        with (
            patch('backend.app.services.title_retrieval.close_full_title_index') as close_index,
            patch('backend.app.services.local_query_interpreter.close_interpreter') as close_interpreter,
        ):
            with TestClient(app):
                close_index.assert_not_called()
                close_interpreter.assert_not_called()
            close_index.assert_called_once_with()
            close_interpreter.assert_called_once_with()

    def test_interpreter_still_closes_if_title_index_cleanup_fails(self):
        with (
            patch('backend.app.services.title_retrieval.close_full_title_index') as close_index,
            patch('backend.app.services.local_query_interpreter.close_interpreter') as close_interpreter,
        ):
            with self.assertRaisesRegex(RuntimeError, 'index close failed'), TestClient(app):
                close_index.side_effect = RuntimeError('index close failed')
            close_interpreter.assert_called_once_with()


class IntelligenceAPI(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = TemporaryDirectory(prefix='dblp-test-', dir=Path(__file__).parent)
        cls.path = Path(cls.temp.name) / 'fixture.duckdb'
        cls.env = patch.dict(os.environ, {'DBLP_DB_PATH': str(cls.path)})
        cls.env.start()
        cls.end = date.today().year - 1
        cls.start = cls.end - 9
        c = duckdb.connect(str(cls.path))
        c.execute('CREATE TABLE authors(author_id BIGINT, name VARCHAR)')
        c.execute("INSERT INTO authors VALUES (1, 'Same Name'), (2, 'Same Name'), (3, 'New Researcher'), (4, 'Solo Researcher'), (5, '100% Literal')")
        c.execute('CREATE TABLE venues(venue_id BIGINT, name VARCHAR)')
        c.execute("INSERT INTO venues VALUES (1, 'Test Journal'), (2, 'New Venue'), (3, 'Empty Venue')")
        c.execute('CREATE TABLE publications(publication_id BIGINT, year INTEGER, venue_id BIGINT, type VARCHAR, title VARCHAR, db_key VARCHAR)')
        papers = [
            (1,2000,1,'article','Quantum Algorithms and Large Language Models','conf/test/p1'),
            (2,cls.start-1,1,'article','Historical Deep Learning Approaches','conf/test/p2'),
            (3,cls.start,1,'article','Computer Vision and Neural Networks','conf/test/p3'),
            (4,cls.end,1,'article','Cybersecurity Intrusion Detection Systems','conf/test/p4'),
            (5,cls.end,2,'article','Blockchain Smart Contracts and Consensus','conf/test/p5'),
            (6,cls.end+1,2,'article','Future Advances in Machine Learning','conf/test/p6'),
            (7,cls.end+2,2,'article','Autonomous Robotics and Navigation','conf/test/p7'),
            (8,None,1,'article','Undated Database Systems Optimization','conf/test/p8'),
            (9,cls.start+1,2,'article','Distributed Systems and Cloud Computing','conf/test/p9')
        ]
        c.executemany("INSERT INTO publications VALUES (?, ?, ?, ?, ?, ?)", papers)
        c.execute('CREATE TABLE publication_authors(publication_id BIGINT, author_id BIGINT)')
        c.executemany('INSERT INTO publication_authors VALUES (?,?)', [(1,1),(2,1),(2,2),(3,2),(3,1),(4,1),(4,3),(5,3),(6,3),(7,3),(8,1),(9,4)])
        c.execute('CREATE TABLE author_stats AS SELECT a.author_id, a.name, COUNT(pa.publication_id) AS publication_count FROM authors a LEFT JOIN publication_authors pa USING(author_id) GROUP BY a.author_id,a.name')
        c.execute('CREATE TABLE venue_stats AS SELECT v.name, COUNT(p.publication_id) AS publication_count FROM venues v LEFT JOIN publications p USING(venue_id) GROUP BY v.name')
        c.execute('CREATE TABLE publication_year_stats AS SELECT year, COUNT(*) AS publication_count FROM publications WHERE year IS NOT NULL GROUP BY year')
        c.execute('CREATE TABLE dashboard_summary AS SELECT (SELECT COUNT(*) FROM publications) AS total_publications, (SELECT COUNT(*) FROM authors) AS total_authors, (SELECT COUNT(*) FROM venues) AS total_venues, MIN(year) AS first_year, MAX(year) AS last_year FROM publications')
        c.execute('CREATE TABLE author_collaboration(author1_id BIGINT, author2_id BIGINT, weight BIGINT)')
        c.execute('INSERT INTO author_collaboration VALUES (1,2,2),(1,3,1)')
        c.execute('CREATE TABLE author_collaboration_dashboard(author1_id BIGINT, author2_id BIGINT, weight BIGINT)')
        c.execute('INSERT INTO author_collaboration_dashboard VALUES (1,2,2),(1,3,1)')
        c.execute('CREATE TABLE author_collaboration_dashboard_named(author1 VARCHAR, author2 VARCHAR, weight BIGINT)')
        c.execute("INSERT INTO author_collaboration_dashboard_named VALUES ('Same Name', 'Same Name', 2)")

        # Topics Fixtures
        c.execute('CREATE TABLE topics(topic_id BIGINT PRIMARY KEY, topic_name VARCHAR, category VARCHAR, description VARCHAR, first_seen_year INT, latest_activity_year INT, publication_count BIGINT, growth_rate FLOAT)')
        c.execute("INSERT INTO topics VALUES (2, 'Computer Vision', 'AI & ML', 'Visual recognition', 2005, 2025, 8, 80.0), (1, 'Artificial Intelligence', 'AI & ML', 'Core intelligent systems', 2000, 2025, 10, 150.0)")
        c.execute('CREATE TABLE topic_keywords(topic_id BIGINT, keyword VARCHAR, weight FLOAT)')
        c.execute("INSERT INTO topic_keywords VALUES (1, 'neural', 1.0), (2, 'vision', 1.0)")
        c.execute('CREATE TABLE publication_topics(publication_id BIGINT, topic_id BIGINT, confidence_score FLOAT)')
        c.execute("INSERT INTO publication_topics VALUES (1, 1, 0.9), (3, 2, 0.8), (4, 2, 0.7), (4, 1, 0.7)")
        c.execute('CREATE TABLE topic_year_stats(topic_id BIGINT, year INT, publication_count BIGINT)')
        c.execute("INSERT INTO topic_year_stats VALUES (1, 2020, 2), (1, 2021, 3), (2, 2020, 1), (2, 2021, 2)")
        c.execute('CREATE TABLE author_topics(author_id BIGINT, topic_id BIGINT, publication_count BIGINT, share_percentage FLOAT)')
        c.execute("INSERT INTO author_topics VALUES (1, 1, 4, 80.0), (3, 2, 3, 60.0)")
        c.execute('CREATE TABLE venue_topics(venue_id BIGINT, topic_id BIGINT, publication_count BIGINT, share_percentage FLOAT)')
        c.execute("INSERT INTO venue_topics VALUES (1, 1, 5, 50.0), (2, 2, 4, 40.0)")

        # Momentum Fixtures
        c.execute('CREATE TABLE author_momentum(author_id BIGINT, name VARCHAR, momentum_rank INT, momentum_score FLOAT, damped_growth_rate FLOAT, raw_growth_rate FLOAT, recent_publications INT, historical_publications INT, recent_collaborators INT, career_stage VARCHAR, career_span INT, primary_topic VARCHAR, explanation VARCHAR)')
        c.execute("INSERT INTO author_momentum VALUES (3, 'New Researcher', 1, 1250.5, 300.0, 300.0, 4, 1, 2, 'Early-Career', 4, 'Computer Vision', 'Ranked #1 with Momentum Score 1250.5: +300.0% acceleration, 4 papers published, 2 active co-authors, Early-Career researcher active in Computer Vision.')")
        c.close()
        clear_cache()
        cls.client = TestClient(app)

    @classmethod
    def tearDownClass(cls):
        cls.client.close()
        clear_cache()
        cls.env.stop()
        cls.temp.cleanup()

    def get(self, url):
        r = self.client.get(url)
        self.assertEqual(r.status_code, 200, r.text)
        return r.json()

    def test_configured_model_providers_are_disabled_for_tests(self):
        self.assertEqual(agentic_rag.GROQ_API_KEY, '')
        self.assertEqual(agentic_rag.OLLAMA_BASE_URL, 'disabled://test/v1')
        self.assertFalse(agentic_rag.is_online_llm_ready())

    def use_fixture_copy(self):
        """Keep the extra search and ranking rows out of other API tests."""
        folder = TemporaryDirectory(dir=self.path.parent)
        self.addCleanup(folder.cleanup)
        path = Path(folder.name) / 'search.duckdb'
        copyfile(self.path, path)
        env = patch.dict(os.environ, {'DBLP_DB_PATH': str(path)})
        env.start()
        self.addCleanup(env.stop)
        clear_cache()
        self.addCleanup(clear_cache)
        return path

    def test_author_suggestions_and_name_searches(self):
        # The exact name has fewer papers. Insert the tied rows in reverse ID order.
        rows = [(12, 'Reed A', 8), (11, 'Reed B', 8), (13, 'Reed', 1),
                (14, 'Alex Reed', 10), (15, 'R%_Lab', 3), (16, 'Rx_Lab', 4),
                (17, 'R%yLab', 5)]
        with duckdb.connect(str(self.use_fixture_copy())) as db:
            db.executemany('INSERT INTO author_stats VALUES (?, ?, ?)', rows)
            db.executemany('INSERT INTO venues VALUES (?, ?)', [(i, n) for i, n, _ in rows])
            db.executemany('INSERT INTO venue_stats VALUES (?, ?)', [(n, p) for _, n, p in rows])

        for route, key, expected in (
            ('authors/suggest', 'author_id', [13, 11, 12, 14]),
            ('authors/search', 'author_id', [14, 11, 12, 13]),
            ('venues/search', 'venue_id', [14, 11, 12, 13]),
        ):
            with self.subTest(route=route):
                url = f'/api/{route}?q='
                self.assertEqual([r[key] for r in self.get(url + 'rEeD')], expected)
                self.assertEqual([r[key] for r in self.get(url + 'REED&limit=2')], expected[:2])
                self.assertEqual([r[key] for r in self.get(url + 'r%25_')], [15])

        # A single letter still matches only the beginning of a name.
        self.assertEqual([r['author_id'] for r in self.get('/api/authors/suggest?q=r')],
                         [11, 12, 17, 16, 15, 13])

    def test_researcher_search_accepts_the_last_name_first(self):
        for name in ('New Researcher', 'Researcher New', 'Researcher, New'):
            for route in ('authors/search', 'authors/suggest', 'authors/catalog', 'search'):
                with self.subTest(route=route, name=name):
                    result = self.get(f'/api/{route}?q=' + quote(name))
                    if route == 'authors/catalog':
                        self.assertEqual(result['total'], 1)
                        result = result['items']
                    elif route == 'search':
                        result = result['authors']
                    self.assertEqual([r['name'] for r in result], ['New Researcher'])

    def test_venue_search_matches_all_words_and_keeps_quoted_phrases(self):
        name = 'Encyclopedia of Algorithms'
        with duckdb.connect(str(self.use_fixture_copy())) as db:
            db.execute('INSERT INTO venues VALUES (20, ?)', [name])
            db.execute('INSERT INTO venue_stats VALUES (?, 1)', [name])

        for term, expected in (
            ('algorithms encyclopedia', [name]),
            ('encyclopedia algorithms', [name]),
            ('algorithms "Encyclopédia of"', [name]),
            ('"encyclopedia algorithms"', []),
            ('encyclopedia missing', []),
        ):
            with self.subTest(term=term):
                rows = self.get('/api/venues/search?q=' + quote(term))
                self.assertEqual([r['name'] for r in rows], expected)
        self.assertEqual(self.client.get('/api/venues/search?q=e').status_code, 422)

    def test_accent_insensitive_name_searches(self):
        # Exact spellings have fewer papers than the prefix and substring matches.
        rows = [(20, 'Éva Côté', 1), (21, 'Eva Cote', 2),
                (22, 'Éva Côté Junior', 10), (23, 'Alex Éva Côté', 12),
                (24, 'E\u0301va Co\u0302te\u0301', 3),
                (25, 'É!%_Lab', 4), (26, 'É!x_Lab', 8),
                (27, 'É!%yLab', 9), (28, 'É%_Lab', 11)]
        names = {i: n for i, n, _ in rows}
        with duckdb.connect(str(self.use_fixture_copy())) as db:
            db.executemany('INSERT INTO author_stats VALUES (?, ?, ?)', rows)
            db.executemany('INSERT INTO venues VALUES (?, ?)', [(i, n) for i, n, _ in rows])
            db.executemany('INSERT INTO venue_stats VALUES (?, ?)', [(n, p) for _, n, p in rows])
            db.execute("INSERT INTO publications VALUES (100, 2020, 20, 'article', 'Éva Côté article', 'test/accent')")

        def search(route, q, **params):
            return self.get(f'/api/{route}?' + urlencode(dict(q=q, **params)))

        expected_all = [23, 22, 24, 21, 20]
        for spelling, expected_suggest in (
            ('Eva Cote', [21, 24, 20, 22, 23]),
            ('éVA CÔTÉ', [20, 24, 21, 22, 23]),
            ('E\u0301va Co\u0302te\u0301', [24, 21, 20, 22, 23]),
        ):
            for route, key, expected in (
                ('authors/search', 'author_id', expected_all),
                ('venues/search', 'venue_id', expected_all),
                ('authors/suggest', 'author_id', expected_suggest),
                ('authors/catalog', 'author_id', expected_all),
            ):
                with self.subTest(route=route, spelling=spelling):
                    result = search(route, spelling)
                    if route.endswith('/catalog'):
                        self.assertEqual(result['total'], len(expected))
                        result = result['items']
                    self.assertEqual([(r[key], r['name']) for r in result],
                                     [(i, names[i]) for i in expected])

        # Prefixes come before other matches even when the latter have more papers.
        with self.subTest(route='authors/suggest', spelling='Eva cot'):
            self.assertEqual([r['author_id'] for r in search('authors/suggest', 'Eva cot')],
                             [22, 24, 21, 20, 23])
        # Folding must not change the meaning of escaped punctuation.
        for spelling in ('e!%_', 'é!%_'):
            for route in ('authors/search', 'authors/suggest', 'authors/catalog', 'venues/search'):
                with self.subTest(route=route, spelling=spelling):
                    result = search(route, spelling)
                    if route.endswith('/catalog'):
                        self.assertEqual(result['total'], 1)
                        result = result['items']
                    self.assertEqual([r['name'] for r in result], [names[25]])

        with self.subTest(route='authors/catalog', paging=True):
            page = search('authors/catalog', 'Cote, Eva', limit=2, offset=1, min_publications=3)
            self.assertEqual((page['total'], page['limit'], page['offset']), (3, 2, 1))
            self.assertEqual([r['author_id'] for r in page['items']], [22, 24])

        # The search dialog delegates to the same author and venue searches.
        unified = search('search', 'Eva Cote')
        with self.subTest(route='search'):
            self.assertEqual([r['author_id'] for r in unified['authors']], expected_all)
            self.assertEqual([r['venue_id'] for r in unified['venues']], expected_all)
            self.assertEqual([r['title'] for r in unified['papers']], ['Éva Côté article'])
            self.assertEqual([r['publication_id'] for r in search('search', 'Éva Côté')['papers']], [100])

    def test_researcher_catalog_sorts_names_without_accents_or_case(self):
        # Duplicate spellings are inserted in reverse ID order to check the tie-breaker.
        rows = [(33, 'Öz Catalog', 4), (30, 'Öz Catalog', 4),
                (31, 'Oz Catalog', 4), (32, 'oz catalog', 2),
                (34, 'Paul Catalog', 7), (35, 'Ümit Catalog', 3),
                (36, 'Uma Catalog', 5), (37, 'Zed Catalog', 1)]
        with duckdb.connect(str(self.use_fixture_copy())) as db:
            db.executemany('INSERT INTO author_stats VALUES (?, ?, ?)', rows)

        for order, expected in (
            ('asc', [3, 31, 32, 30, 33, 34, 1, 2, 4, 36, 35, 37]),
            ('desc', [37, 35, 36, 4, 1, 2, 34, 30, 33, 32, 31, 3]),
        ):
            with self.subTest(sort='name', order=order):
                url = f'/api/authors/catalog?sort_by=name&order={order}'
                full = self.get(url)
                self.assertEqual(full['total'], len(expected))
                self.assertEqual([r['author_id'] for r in full['items']], expected)
                names = {r['author_id']: r['name'] for r in full['items']}
                self.assertEqual({i: names[i] for i, _, _ in rows}, {i: n for i, n, _ in rows})

                paged = []
                for offset in range(0, len(expected), 3):
                    page = self.get(url + f'&limit=3&offset={offset}')
                    self.assertEqual(page['total'], len(expected))
                    paged.extend(r['author_id'] for r in page['items'])
                self.assertEqual(paged, expected)
                self.assertEqual(self.get(url + f'&offset={len(expected)}')['items'], [])

        for order, expected in (
            ('asc', [37, 32, 35, 30, 31, 33, 36, 34]),
            ('desc', [34, 36, 30, 31, 33, 35, 32, 37]),
        ):
            with self.subTest(sort='papers', order=order):
                page = self.get(f'/api/authors/catalog?q=Catalog&sort_by=papers&order={order}')
                self.assertEqual(page['total'], len(expected))
                self.assertEqual([r['author_id'] for r in page['items']], expected)

    def test_researcher_catalog_filters_by_most_frequent_topic(self):
        with duckdb.connect(str(self.use_fixture_copy())) as db:
            db.execute("""INSERT INTO author_momentum (author_id, primary_topic)
                          VALUES (1, 'Artificial Intelligence'), (2, 'Computer Vision')""")
            # Author 1 has a Computer Vision paper, but it is not their main topic.
            db.execute("INSERT INTO author_topics VALUES (1, 2, 1, 20.0)")

        url = '/api/authors/catalog?topic_id=2'
        result = self.get(url)
        self.assertEqual(result['total'], 2)
        self.assertEqual([(a['author_id'], a['primary_topic']) for a in result['items']],
                         [(3, 'Computer Vision'), (2, 'Computer Vision')])
        page = self.get(url + '&limit=1&offset=1')
        self.assertEqual(page['total'], 2)
        self.assertEqual(page['items'], result['items'][1:])
        filtered = self.get(url + '&min_publications=3')
        self.assertEqual(filtered['total'], 1)
        self.assertEqual(filtered['items'], result['items'][:1])
        missing = self.get('/api/authors/catalog?topic_id=999')
        self.assertEqual((missing['total'], missing['items']), (0, []))
        self.assertEqual(self.client.get('/api/authors/catalog?topic_id=' + '9' * 200).status_code, 422)

    def test_longest_active_requires_twenty_papers_and_counts_both_years(self):
        with duckdb.connect(str(self.use_fixture_copy())) as db:
            for author_id, papers, start in [(11, 19, 1950), (12, 20, 2000), (13, 21, 2010)]:
                db.execute('INSERT INTO author_stats VALUES (?, ?, ?)',
                           (author_id, f'Author {author_id}', papers))
                ids = [author_id * 100 + i for i in range(papers)]
                db.executemany('INSERT INTO publications (publication_id, year) VALUES (?, ?)',
                               [(pid, start if pid == ids[0] else 2020) for pid in ids])
                db.executemany('INSERT INTO publication_authors VALUES (?, ?)',
                               [(pid, author_id) for pid in ids])

        url = '/api/authors/longest-active'
        rows = self.get(url)
        self.assertEqual([(r['author_id'], r['papers'], r['career_span']) for r in rows],
                         [(12, 20, 21), (13, 21, 11)])
        self.assertEqual(self.get(url + '?limit=1'), rows[:1])

    def test_author_profile_counts_and_identity(self):
        a = self.get('/api/authors/1')
        self.assertEqual(a['total_publications'], 5)
        self.assertEqual(a['first_publication_year'], 2000)
        self.assertEqual(a['last_publication_year'], self.end)
        self.assertEqual(a['active_years'], 4)
        self.assertEqual(a['collaborator_count'], 2)
        self.assertEqual(a['collaboration_strength'], 3)
        self.assertEqual(a['collaborators'][0]['author_id'], 2)
        self.assertEqual(a['collaborators'][0]['shared_papers'], 2)
        self.assertIsNotNone(a['collaborators'][0]['coauthorship_share'])
        self.assertIn('total_solo_papers', a)
        self.assertIn('total_collaborative_papers', a)
        self.assertIn('collaboration_ratio', a)
        self.assertIn('productivity_breakdown', a)
        self.assertEqual(a['top_venues'][0]['papers'], 5)
        self.assertEqual(sum(r['count'] for r in a['yearly_activity']), 4)

    def test_authors_keep_the_order_of_the_paper(self):
        # Paper 3 is not in id order and paper 4 is not in name order.
        self.assertEqual([a['author_id'] for a in self.get('/api/publications/3')['authors']], [2, 1])
        found = self.get('/api/publications/search?q=Cybersecurity')['items'][0]
        self.assertEqual([a['author_id'] for a in found['authors']], [1, 3])

    def test_author_without_publications(self):
        a = self.get('/api/authors/5')
        self.assertIsNone(a['first_publication_year'])
        self.assertEqual(a['career_duration'], 0)
        self.assertEqual(a['yearly_activity'], [])

    def test_calendar_gaps_and_zero_baseline(self):
        rows = self.get('/api/publications/timeline')
        by_year = {r['year']:r for r in rows}
        self.assertEqual(by_year[2001]['count'], 0)
        self.assertEqual(by_year[2001]['growth_rate'], -100)
        self.assertIsNone(by_year[self.start-1]['growth_rate'])

    def test_venue_profile(self):
        v = self.get('/api/venues/1')
        self.assertEqual(v['total_publications'], 5)
        self.assertEqual(v['author_count'], 3)
        self.assertEqual(v['active_years'], 4)
        self.assertEqual(v['top_authors'][0]['author_id'], 1)
        self.assertEqual(v['top_authors'][0]['papers'], 5)
        self.assertEqual(v['top_topics'], [
            {'topic_id': 1, 'topic_name': 'Artificial Intelligence', 'publication_count': 5},
        ])

    def test_venue_topics_are_scoped_ranked_and_limited(self):
        with duckdb.connect(str(self.use_fixture_copy())) as db:
            db.executemany('INSERT INTO topics(topic_id, topic_name) VALUES (?, ?)',
                           [(i, f'Topic {i}') for i in range(3, 14)])
            # Insert tied rows in reverse ID order; a different venue has topic 2.
            db.executemany('INSERT INTO venue_topics VALUES (?, ?, ?, ?)',
                           [(1, i, 4 if i >= 6 else 3, 0.0) for i in range(13, 2, -1)])
        rows = self.get('/api/venues/1')['top_topics']
        self.assertEqual([(r['topic_id'], r['publication_count']) for r in rows],
                         [(1, 5)] + [(i, 4) for i in range(6, 14)] + [(3, 3)])
        self.assertEqual(rows[1]['topic_name'], 'Topic 6')

    def test_empty_venue(self):
        v = self.get('/api/venues/3')
        self.assertEqual(v['total_publications'], 0)
        self.assertEqual(v['top_authors'], [])
        self.assertEqual(v['top_topics'], [])
        self.assertIsNone(v['first_publication_year'])

    def test_venue_trends_and_heatmap_keep_commas_in_repeated_names(self):
        with duckdb.connect() as db:
            db.execute("CREATE TABLE venues(venue_id INT, name VARCHAR)")
            db.execute("INSERT INTO venues VALUES (1, 'A, B'), (2, 'C'), (3, 'D')")
            db.execute("CREATE TABLE publications(venue_id INT, year INT)")
            db.execute("INSERT INTO publications VALUES (1, 2020), (2, 2021), (3, 2022)")
            with patch('backend.app.services.duckdb.get_connection', side_effect=db.cursor):
                params = '?venues=D&venue=A%2C%20B&venue=C'
                rows = self.get('/api/venues/trends' + params)
                heatmap = self.get('/api/venues/heatmap' + params)
        self.assertEqual(rows, [
            {'year': 2020, 'venue': 'A, B', 'count': 1},
            {'year': 2021, 'venue': 'C', 'count': 1},
            {'year': 2022, 'venue': 'D', 'count': 1},
        ])
        self.assertEqual(heatmap, rows)

    def test_venue_trends_legacy_names_and_limit(self):
        url = '/api/venues/trends'
        self.assertEqual(self.get(url + '?venues=Test%20Journal,New%20Venue'),
                         self.get(url + '?venue=Test%20Journal&venue=New%20Venue'))
        names = [str(i) for i in range(12)]
        self.assertEqual(self.client.get(url, params={'venue': names}).status_code, 200)
        self.assertEqual(self.client.get(url, params={'venue': names + ['extra']}).status_code, 422)
        self.assertEqual(self.client.get(url, params={'venue': names, 'venues': 'extra'}).status_code, 422)

    def test_venue_heatmap_counts_distinct_names_across_both_parameters(self):
        url = '/api/venues/heatmap'
        names = [str(i) for i in range(19)]
        params = {'venues': ','.join(names), 'venue': [' 0 ', 'A, B']}
        self.assertEqual(self.client.get(url, params=params).status_code, 200)
        params['venue'].append('extra')
        self.assertEqual(self.client.get(url, params=params).status_code, 422)

    def test_rising_boundaries_and_zero_history(self):
        d = self.get('/api/authors/rising?minimum_recent=1')
        self.assertEqual((d['recent_start'], d['recent_end']), (self.start, self.end))
        rows = {r['id']:r for r in d['items']}
        self.assertEqual(rows[1]['historical_publications'], 2)
        self.assertEqual(rows[1]['recent_publications'], 2)
        self.assertEqual(rows[1]['growth_rate'], 0)
        self.assertEqual(rows[3]['recent_publications'], 2)
        self.assertIsNone(rows[3]['growth_rate'])
        self.assertIsNone(d['items'][-1]['growth_rate'])

    def test_rising_pagination_and_sort(self):
        first = self.get('/api/authors/rising?minimum_recent=1&sort=recent_publications&order=asc&limit=1')
        second = self.get('/api/authors/rising?minimum_recent=1&sort=recent_publications&order=asc&limit=1&offset=1')
        self.assertEqual(first['total'], 4)
        self.assertNotEqual(first['items'][0]['id'], second['items'][0]['id'])
        empty = self.get('/api/authors/rising?minimum_recent=1&offset=100')
        self.assertEqual(empty['total'], 4)
        self.assertEqual(empty['items'], [])

    def test_venue_growth(self):
        rows = {r['id']:r for r in self.get('/api/venues/growth?minimum_recent=1')['items']}
        self.assertEqual(rows[1]['recent_publications'], 2)
        self.assertEqual(rows[1]['historical_publications'], 2)
        self.assertIsNone(rows[2]['growth_rate'])
        self.assertEqual(rows[2]['recent_publications'], 2)

    def test_search_ids_and_literal_wildcards(self):
        results = self.get('/api/search?q=Same')
        self.assertEqual({r['author_id'] for r in results['authors']}, {1,2})
        literal = self.get('/api/search?q=100%25')
        self.assertEqual([r['author_id'] for r in literal['authors']], [5])
        self.assertEqual(self.get('/api/search?q=%25%25')['authors'], [])
        self.assertTrue(results['papers_available'])
        self.assertIn('papers', results)
        self.assertEqual(len(self.get('/api/search?q=Venue&limit=1')['venues']), 1)

    def test_titles_contain_all_words_in_any_order(self):
        titles = {101: 'Zeta Query Optimization in Large Trees', 102: 'Optimization of a Zeta Query',
                  103: 'Zeta R Trees', 104: 'Zeta 100% _ Wow!', 105: 'Zeta 1000 Wow',
                  106: 'Zeta Paul Erdős', 107: 'Zeta Erdos and Paul'}
        with duckdb.connect(str(self.use_fixture_copy())) as db:
            db.executemany("INSERT INTO publications VALUES (?, 2020, 1, 'article', ?, NULL)", list(titles.items()))

        for text, expected in (
            ('query optimization', {101, 102}),
            ('OPTIMIZATION   query', {101, 102}),
            ('"query optimization"', {101}),
            ('"optimization query"', set()),
            ('“query optimization”', {101}),
            ('zeta "query optimization"', {101}),
            ('"query optimization" "large trees"', {101}),
            ('"query optimization', {101, 102}),
            ('query optimization"', {101, 102}),
            ('r zeta trees', {101, 103}),
            ('zeta "r trees"', {103}),
            ('zeta 100%', {104}),
            ('zeta _', {104}),
            ('zeta wow!', {104}),
            ('Paul Erdos', {106, 107}),
            ('ERDŐS Paul', {106, 107}),
            ('"Paul Erdos"', {106}),
            ('“Paul Erdo\u030bs”', {106}),
            ('""', set()),
            (' '.join(['zeta'] * 20), set(titles)),
        ):
            with self.subTest(text=text):
                found = self.get('/api/publications/search?q=' + quote(text))
                self.assertEqual({p['publication_id'] for p in found['items']}, expected)
                self.assertEqual(found['total'], len(expected))
                suggested = self.get('/api/search?limit=20&q=' + quote(text))['papers']
                self.assertEqual({p['publication_id'] for p in suggested}, expected)

        too_many = quote(' '.join(['zeta'] * 21))
        for route in ('publications/search', 'search'):
            response = self.client.get(f'/api/{route}?q={too_many}')
            self.assertEqual(response.status_code, 422)
            self.assertIn('at most 20 words', response.json()['detail'])

    def test_graph_ids_caps_and_metrics(self):
        g = self.get('/api/collaboration?author_id=1&limit=2')
        self.assertEqual(len(g['nodes']), 2)
        self.assertEqual(g['center_id'], '1')
        self.assertTrue(g['truncated'])
        self.assertEqual(g['matching_collaborators'], 2)
        self.assertEqual(g['edges'], [{'source':'1','target':'2','weight':2}])
        center = next(n for n in g['nodes'] if n['id']=='1')
        self.assertEqual(center['publications'], 5)
        self.assertEqual(center['collaborators'], 2)

    def test_graph_year_filter(self):
        g = self.get(f'/api/collaboration?author_id=1&start_year={self.end}&end_year={self.end}')
        self.assertEqual(g['edges'], [{'source':'1','target':'3','weight':1}])
        empty = self.get(f'/api/collaboration?author_id=1&start_year={self.end}&min_weight=2')
        self.assertEqual(empty['edges'], [])
        self.assertEqual(len(empty['nodes']), 1)

    def ask(self, question):
        return self.client.post('/api/assistant/query', json={'query': question}).json()

    def test_assistant_tries_accents_only_after_exact_names(self):
        with duckdb.connect(str(self.use_fixture_copy())) as db:
            db.execute("INSERT INTO authors VALUES (20, 'M. Tamer Özsu'), (21, 'Fatma Özcan'), (22, 'Fatma Ozcan')")
            db.execute("INSERT INTO venues VALUES (20, 'Café Review'), (21, 'École'), (22, 'Ècole')")

        for typed, stored in [('M. Tamer Ozsu', 'M. Tamer Özsu'), ('Fatma Ozcan', 'Fatma Ozcan'),
                              ('Fatma Özcan', 'Fatma Özcan'), ('CAFE Review', 'Café Review')]:
            with self.subTest(name=typed):
                answer = self.ask(f'How many papers did {typed} publish?')
                self.assertEqual(answer['status'], 'answered', answer)
                self.assertTrue(answer['answer'].startswith(stored + ' has '), answer)

        for question in ('How many papers did Fátma Ozcan publish?', 'How many papers in Ecole?'):
            answer = self.ask(question)
            self.assertEqual(answer['status'], 'ambiguous', answer)
            self.assertEqual(len(answer['sources']), 2)
        self.assertEqual(self.ask('How many papers did Tamer Ozsu publish?')['status'], 'not_found')

    def test_assistant_finds_venue_name_ending_with_period(self):
        with duckdb.connect(str(self.use_fixture_copy())) as db:
            db.execute("INSERT INTO venues VALUES (20, 'Proc. Test Endow.')")
            db.execute("INSERT INTO publications VALUES (20, 2000, 20, 'article', 'Period Venue Paper', 'conf/test/p20')")

        for question in ('How many papers are in Proc. Test Endow.?',
                         'How many papers are in Proc. Test Endow.'):
            with self.subTest(question=question):
                answer = self.ask(question)
                self.assertEqual(answer['status'], 'answered', answer)
                self.assertIn('Proc. Test Endow.', answer['answer'])
                self.assertEqual(answer['sources'][0]['href'], '/venues/20')
                self.assertEqual(answer['calculations'][0]['result']['publication_count'], 1)

        answer = self.ask('How many papers did New Researcher publish in Proc. Test Endow.?')
        self.assertEqual(answer['status'], 'answered', answer)
        self.assertIn(' in Proc. Test Endow. Author names', answer['answer'])

        for question in ('Compare Test Journal and Proc. Test Endow.',
                         'Compare Test Journal and Proc. Test Endow.?'):
            with self.subTest(question=question):
                answer = self.ask(question)
                self.assertEqual(answer['status'], 'answered', answer)
                self.assertEqual(answer['calculations'][0]['filters']['entity_ids'], [1, 20])

        for question in ('Papers per year of Proc. Test Endow.',
                         'Papers per year of Proc. Test Endow.?'):
            with self.subTest(question=question):
                answer = self.ask(question)
                self.assertEqual(answer['status'], 'answered', answer)
                self.assertIn('Proc. Test Endow.', answer['answer'])
                self.assertEqual([s['kind'] for s in answer['sources']], ['venue'])

        answer = self.ask('How many papers are in Test Journal.')
        self.assertEqual(answer['status'], 'answered', answer)
        self.assertEqual(answer['sources'][0]['href'], '/venues/1')

        answer = self.ask('How many papers are in Atlantis.')
        self.assertEqual(answer['status'], 'not_found', answer)
        self.assertIn('“Atlantis”', answer['answer'])

    def test_paper_count_accepts_the_year_before_the_venue(self):
        for stem, period, place in (
            ('How many papers were published', f'in {self.end}', 'in New Venue'),
            ('How many publications', f'between {self.start} and {self.end}', 'in New Venue'),
            ('How many papers are there', f'since {self.start}', 'at Test Journal'),
        ):
            with self.subTest(period=period):
                expected = self.ask(f'{stem} {place} {period}?')
                self.assertEqual(expected['status'], 'answered', expected)
                answer = self.ask(f'{stem} {period} {place}?')
                for key in ('status', 'answer', 'sources', 'calculations'):
                    self.assertEqual(answer[key], expected[key])

    def test_year_in_a_venue_name_does_not_filter_papers(self):
        with duckdb.connect(str(self.use_fixture_copy())) as db:
            db.execute("UPDATE venues SET name = '2005 Workshop' WHERE venue_id = 2")

        for question, count in (('How many papers in 2005 Workshop?', 4),
                                (f'How many papers in 2005 Workshop in {self.end}?', 1),
                                (f'How many papers in {self.end} at 2005 Workshop?', 1)):
            with self.subTest(question=question):
                answer = self.ask(question)
                self.assertEqual(answer['status'], 'answered', answer)
                self.assertEqual(answer['sources'][0]['href'], '/venues/2')
                self.assertEqual(answer['calculations'][0]['result']['publication_count'], count)

    def test_annual_counts_with_passive_and_present_tense_questions(self):
        for question, reference in (
            ('How many papers were published per year', 'Papers per year'),
            ('How many papers does Test Journal publish per year', 'Papers per year for Test Journal'),
        ):
            for period in ('', ' since 2000'):
                with self.subTest(question=question, period=period):
                    expected = self.ask(reference + period + '?')
                    answer = self.ask(question + period + '?')
                    self.assertEqual(answer['status'], 'answered', answer)
                    self.assertEqual(answer['answer'], expected['answer'])
                    self.assertEqual(answer['calculations'], expected['calculations'])

    def test_each_year_questions_match_per_year_trends(self):
        cases = (
            ('Papers each year', 'Papers per year'),
            ('How many papers are published each year', 'Papers per year'),
            ('How many papers were published each year', 'Papers per year'),
            ('Publications each year for Test Journal', 'Papers per year for Test Journal'),
            ('Papers each year by New Researcher', 'Papers per year by New Researcher'),
            ('How many papers does Test Journal publish each year', 'Papers per year for Test Journal'),
            ('How many papers did New Researcher publish each year', 'Papers per year for New Researcher'),
            ('How many papers each year did New Researcher publish', 'Papers per year for New Researcher'),
        )
        for question, reference in cases:
            for period in ('', ' since 2000'):
                with self.subTest(question=question, period=period):
                    expected = self.ask(reference + period + '?')
                    self.assertEqual(expected['status'], 'answered', expected)
                    answer = self.ask(question + period + '?')
                    for key in ('status', 'answer', 'sources', 'calculations'):
                        self.assertEqual(answer[key], expected[key], answer)

        answer = self.ask('Papers each year in Atlantis?')
        self.assertEqual(answer['status'], 'not_found', answer)
        answer = self.ask('Papers each year about graph algorithms?')
        self.assertEqual(answer['status'], 'outside_scope', answer)

    def test_per_year_publish_questions_match_named_trends(self):
        for name in ('New Researcher', 'Test Journal'):
            expected = self.ask(f'Papers per year for {name}')
            self.assertEqual(expected['status'], 'answered', expected)
            for question in (f'How many papers did {name} publish per year?',
                             f'How many papers per year did {name} publish?'):
                with self.subTest(question=question):
                    answer = self.ask(question)
                    self.assertEqual(answer['status'], 'answered', answer)
                    self.assertEqual(answer['answer'], expected['answer'])
                    self.assertEqual(answer['sources'], expected['sources'])

        count = self.ask('How many papers did Test Journal publish in 2000?')
        self.assertEqual(count['status'], 'answered', count)
        self.assertEqual(count['calculations'][0]['result']['publication_count'], 1)

    def test_assistant_trend_is_about_the_named_venue_or_author(self):
        everything = self.ask('Papers per year')
        self.assertEqual(everything['status'], 'answered')
        for name, kind in (('Test Journal', 'venue'), ('New Researcher', 'author')):
            with self.subTest(name=name):
                answer = self.ask(f'Show the publication trend for {name}')
                self.assertEqual(answer['status'], 'answered')
                self.assertIn(name, answer['answer'])
                self.assertNotEqual(answer['answer'].split('\n')[1:], everything['answer'].split('\n')[1:])
                self.assertEqual([s['kind'] for s in answer['sources']], [kind])
        self.assertEqual(self.ask('Papers per year in Atlantis')['status'], 'not_found')

    def test_peak_year_alternative_word_orders(self):
        for question, reference in (
            ('In which year were the most papers published', 'Which year had the most papers'),
            ('Which year did Test Journal publish most papers', 'Which year did Test Journal publish the most papers'),
        ):
            for period in ('', ' before 2005'):
                with self.subTest(question=question, period=period):
                    expected = self.ask(reference + period + '?')
                    answer = self.ask(question + period + '?')
                    self.assertEqual(answer['status'], 'answered', answer)
                    self.assertEqual(answer['answer'], expected['answer'])
                    self.assertEqual(answer['sources'], expected['sources'])
                    self.assertEqual(answer['calculations'], expected['calculations'])

    def test_assistant_answers_which_year_had_the_most_papers(self):
        answer = self.ask('Which year had the most papers?')
        self.assertEqual(answer['status'], 'answered', answer)
        self.assertIn(f'is {self.end}, with 2 publication records', answer['answer'])
        self.assertNotIn('2,025', answer['answer'])

        by_researcher = self.ask('Which year did New Researcher publish the most papers?')
        self.assertEqual(by_researcher['status'], 'answered', by_researcher)
        self.assertIn(f'{self.end}, with 2 publication records', by_researcher['answer'])
        self.assertEqual([source['href'] for source in by_researcher['sources']], ['/authors/3'])

        by_venue = self.ask('Which year did Test Journal publish the most papers?')
        self.assertEqual(by_venue['status'], 'answered', by_venue)
        for year in (2000, self.start - 1, self.start, self.end):
            self.assertIn(str(year), by_venue['answer'])
        self.assertIn('1 publication record each', by_venue['answer'])
        self.assertEqual([source['href'] for source in by_venue['sources']], ['/venues/1'])

        self.assertEqual(self.ask('Which year did Atlantis publish the most papers?')['status'], 'not_found')

    def test_dashed_year_ranges_match_explicit_ranges(self):
        for question in ('How many papers in Test Journal', 'Top venues'):
            expected = self.ask(question + ' from 2000 to 2005?')
            self.assertEqual(expected['status'], 'answered', expected)
            for period in ('from 2000-2005', '2000-2005', 'from 2000–2005', '2000 – 2005', 'in 2000-2005'):
                with self.subTest(question=question, period=period):
                    answer = self.ask(f'{question} {period}?')
                    self.assertEqual(answer['status'], 'answered', answer)
                    self.assertEqual(answer['calculations'], expected['calculations'])
                    self.assertEqual(answer['answer'], expected['answer'])

    def test_decades_match_inclusive_year_ranges(self):
        for question in ('How many papers were published', 'How many papers did New Researcher publish',
                         'Top venues'):
            with self.subTest(question=question):
                answer = self.ask(question + ' in the 2020s?')
                explicit = self.ask(question + ' from 2020 to 2029?')
                self.assertEqual(answer['status'], 'answered', answer)
                self.assertEqual(answer['calculations'], explicit['calculations'])
                filters = answer['calculations'][0]['filters']
                self.assertEqual(filters['year_from_inclusive'], 2020)
                self.assertEqual(filters['year_to_inclusive'], 2029)
        self.assertNotEqual(self.ask('Top venues in the 2021s')['status'], 'answered')

    def test_all_author_ranking_deduplicates_before_limiting(self):
        with duckdb.connect(str(self.use_fixture_copy())) as db:
            db.execute("INSERT INTO authors VALUES (6, NULL)")
            db.execute("INSERT INTO publication_authors SELECT publication_id, 6 FROM publications")
            db.execute("INSERT INTO publication_authors VALUES (4, 3), (9, 3)")

        rows = tools.author_ranking(limit=3).row['authors']
        self.assertEqual([(a['author_id'], a['name'], a['publication_count']) for a in rows],
                         [(1, 'Same Name', 5), (3, 'New Researcher', 5), (2, 'Same Name', 2)])
        self.assertEqual(tools.author_ranking(year_from=2000, year_to=2000).row['authors'],
                         [{'author_id': 1, 'name': 'Same Name', 'publication_count': 1}])
        venue = tools.author_ranking(venue_id=2).row['authors']
        self.assertEqual([(a['author_id'], a['publication_count']) for a in venue], [(3, 4), (4, 1)])
        author_venues = tools.venue_ranking(author_id=3).row['venues']
        self.assertEqual([(v['venue_id'], v['publication_count']) for v in author_venues], [(2, 4), (1, 1)])
        self.assertEqual(
            [(v['venue_id'], v['publication_count']) for v in tools.venue_ranking(limit=1, author_id=3).row['venues']],
            [(2, 4)],
        )

    def test_assistant_ranking_limits_and_years(self):
        for question, limit in (
            ('Top 1 venue', 1), ('Top 5 venues', 5), ('Which 1 venue published the most papers?', 1),
            ('Top 3 researchers', 3), ('Top venues in 2000', 10), ('Top 5 venues in 2000', 5),
            ('Which 3 venues published the most papers?', 3), ('Top 20 researchers', 10),
        ):
            with self.subTest(question=question):
                answer = self.ask(question)
                self.assertEqual(answer['status'], 'answered', answer)
                filters = answer['calculations'][0]['filters']
                self.assertEqual(filters['limit'], limit)
                self.assertLessEqual(len(answer['sources']), limit)
                self.assertEqual('at most 10' in answer['answer'], question == 'Top 20 researchers')
                if '2000' in question:
                    self.assertEqual(filters['year_from_inclusive'], 2000)
                    self.assertIn('1 publication', answer['answer'])
                    self.assertNotIn('1 publications', answer['answer'])

    def test_assistant_ranks_authors_within_a_venue(self):
        profile = self.get('/api/venues/1')['top_authors']
        for question, limit in (('Top authors in Test Journal', 10),
                                ('Top 2 researchers in test journal?', 2)):
            with self.subTest(question=question):
                answer = self.ask(question)
                self.assertEqual(answer['status'], 'answered', answer)
                self.assertIn('Test Journal', answer['answer'].splitlines()[0])
                self.assertIn('Same Name — 5 distinct publications', answer['answer'])
                self.assertIn('/venues/1', [s['href'] for s in answer['sources']])
                calculation = answer['calculations'][0]
                self.assertEqual(calculation['filters'], {'limit': limit, 'venue_id': 1})
                self.assertEqual([(a['author_id'], a['publication_count']) for a in calculation['result']['authors']],
                                 [(a['author_id'], a['papers']) for a in profile[:limit]])

        answer = self.ask(f'Top authors in Test Journal in {self.end}')
        self.assertEqual(answer['status'], 'answered', answer)
        authors = answer['calculations'][0]['result']['authors']
        self.assertEqual([(a['author_id'], a['publication_count']) for a in authors], [(1, 1), (3, 1)])
        self.assertEqual(self.ask('Top authors in Empty Venue')['status'], 'insufficient_evidence')
        self.assertEqual(self.ask('Top authors in Unknown Venue')['status'], 'not_found')
        self.assertNotEqual(self.ask('Top authors about databases')['status'], 'answered')
        self.assertNotIn('venue_id', self.ask('Top authors in 2000')['calculations'][0]['filters'])

    def test_assistant_understands_venue_author_ranking_variants(self):
        for question, canonical in (
            ('Who are the top authors in Test Journal?', 'Top authors in Test Journal'),
            ('Top authors at Test Journal', 'Top authors in Test Journal'),
            ('Most prolific authors in Test Journal', 'Top authors in Test Journal'),
            ('Who are the top 2 researchers at Test Journal?', 'Top 2 researchers in Test Journal'),
            ('Who are the top two authors in Test Journal in 2000?', 'Top 2 authors in Test Journal in 2000'),
            ('2 most prolific authors at Test Journal in 2000', 'Top 2 authors in Test Journal in 2000'),
            ('Who are the two most productive researchers at Test Journal?', 'Top 2 researchers in Test Journal'),
        ):
            with self.subTest(question=question):
                expected = self.ask(canonical)
                answer = self.ask(question)
                self.assertEqual(expected['status'], 'answered', expected)
                self.assertEqual(answer['status'], 'answered', answer)
                for key in ('answer', 'sources', 'calculations'):
                    self.assertEqual(answer[key], expected[key])
                self.assertEqual(answer['calculations'][0]['filters']['venue_id'], 1)

        for question, canonical in (
            ('Who are the top authors?', 'Top authors'),
            ('Who are the top authors in 2000?', 'Top authors in 2000'),
            ('Most prolific authors in 2000', 'Top authors in 2000'),
        ):
            with self.subTest(question=question):
                answer = self.ask(question)
                self.assertEqual(answer['status'], 'answered', answer)
                self.assertEqual(answer['calculations'], self.ask(canonical)['calculations'])
                self.assertNotIn('venue_id', answer['calculations'][0]['filters'])
        answer = self.ask('Who are the top authors in 2005?')
        expected = self.ask('Top authors in 2005')
        for key in ('status', 'answer', 'sources', 'calculations'):
            self.assertEqual(answer[key], expected[key])
        for question in ('Top authors about databases', 'Most prolific authors about databases'):
            with self.subTest(question=question):
                self.assertNotEqual(self.ask(question)['status'], 'answered')

    def test_assistant_lists_main_venues_of_an_author(self):
        profile = self.get('/api/authors/3')['top_venues']
        for question in (
            'Top venues of New Researcher',
            'Which venues does New Researcher publish in?',
            'What are New Researcher’s main venues?',
            'Main venues of New Researcher',
        ):
            with self.subTest(question=question):
                answer = self.ask(question)
                self.assertEqual(answer['status'], 'answered', answer)
                self.assertIn('New Researcher', answer['answer'].splitlines()[0])
                self.assertIn('New Venue — 3 publications', answer['answer'])
                self.assertIn('Test Journal — 1 publication', answer['answer'])
                self.assertIn('/authors/3', [s['href'] for s in answer['sources']])
                calculation = answer['calculations'][0]
                self.assertEqual(calculation['filters'], {'limit': 10, 'author_id': 3})
                self.assertEqual(
                    [(v['venue_id'], v['publication_count']) for v in calculation['result']['venues']],
                    [(v['venue_id'], v['papers']) for v in profile[:10]],
                )

        limited = self.ask('Top 5 venues of New Researcher')
        self.assertEqual(limited['status'], 'answered', limited)
        self.assertEqual(limited['calculations'][0]['filters'], {'limit': 5, 'author_id': 3})

        top1 = self.ask('Top 1 venues of New Researcher')
        self.assertEqual(top1['status'], 'answered', top1)
        self.assertEqual(top1['calculations'][0]['filters'], {'limit': 1, 'author_id': 3})
        self.assertEqual(len(top1['calculations'][0]['result']['venues']), 1)

        with_year = self.ask(f'Top venues of New Researcher in {self.end}')
        self.assertEqual(with_year['status'], 'answered', with_year)
        self.assertEqual(
            with_year['calculations'][0]['filters'],
            {'limit': 10, 'author_id': 3, 'year_from_inclusive': self.end, 'year_to_inclusive': self.end},
        )
        self.assertEqual(
            [(v['venue_id'], v['publication_count']) for v in with_year['calculations'][0]['result']['venues']],
            [(1, 1), (2, 1)],
        )

        self.assertEqual(self.ask('Top venues of 100% Literal')['status'], 'insufficient_evidence')
        self.assertEqual(self.ask('Top venues of Unknown Person')['status'], 'not_found')
        self.assertEqual(self.ask('Top venues of Same Name')['status'], 'ambiguous')
        plain = self.ask('Top venues')
        self.assertEqual(plain['status'], 'answered', plain)
        self.assertEqual(plain['calculations'][0]['filters'], {'limit': 10})
        self.assertNotIn('author_id', plain['calculations'][0]['filters'])
        for question in ('Which venues have the most papers published?', 'What are the top venues for papers?'):
            with self.subTest(question=question):
                self.assertEqual(self.ask(question)['answer'], plain['answer'])

    def test_venue_author_ranking_does_not_treat_venue_name_as_count(self):
        with duckdb.connect(str(self.use_fixture_copy())) as db:
            db.execute("UPDATE venues SET name = 'Five Journal' WHERE venue_id = 1")
        answer = self.ask('Who are the top authors at Five Journal?')
        self.assertEqual(answer['status'], 'answered', answer)
        self.assertEqual(answer['calculations'][0]['filters'], {'limit': 10, 'venue_id': 1})

    def test_assistant_ranks_authors_when_a_venue_ends_with_a_question_mark(self):
        with duckdb.connect(str(self.use_fixture_copy())) as db:
            db.execute("UPDATE venues SET name = 'Which Journal?' WHERE venue_id = 1")
        answer = self.ask('Top authors in Which Journal?')
        self.assertEqual(answer['status'], 'answered', answer)
        self.assertEqual(answer['calculations'][0]['filters']['venue_id'], 1)

    def test_assistant_understands_number_words_in_rankings(self):
        for question, digits in (('Top five venues', 'Top 5 venues'), ('Top three authors', 'Top 3 authors'),
                                 ('Five venues with the most papers', '5 venues with the most papers'),
                                 ('Three researchers with the most papers', '3 researchers with the most papers'),
                                 ('Two authors with the most publications', '2 authors with the most publications'),
                                 ('Top ten venues', 'Top 10 venues'), ('Top one venue', 'Top 1 venue')):
            with self.subTest(question=question):
                answer = self.ask(question)
                self.assertEqual(answer['status'], 'answered', answer)
                self.assertEqual(answer['answer'], self.ask(digits)['answer'])
                self.assertEqual(answer['calculations'], self.ask(digits)['calculations'])
        for question, limit in (('Which five venues published the most papers?', 5),
                                ('Five most prolific authors', 5), ('Top five largest venues', 5),
                                ('Five biggest venues', 5), ('Three most productive authors', 3),
                                ('The three most productive researchers', 3),
                                ('Top five venues in 2000', 5)):
            with self.subTest(question=question):
                answer = self.ask(question)
                self.assertEqual(answer['status'], 'answered', answer)
                self.assertEqual(answer['calculations'][0]['filters']['limit'], limit)
                self.assertLessEqual(len(answer['sources']), limit)
                if '2000' in question:
                    self.assertEqual(answer['calculations'][0]['filters']['year_from_inclusive'], 2000)
        # A number word that is part of a venue name is a condition, not the
        # length of the list, and another condition is still not dropped.
        for question in ('Who are the top authors at Five Journal?',
                         'Top five venues about databases'):
            with self.subTest(question=question):
                self.assertNotEqual(self.ask(question)['status'], 'answered')

    def test_ranking_headings_name_the_years_counted(self):
        for question, interval in (
            ('Top 5 authors in 2000', 'in 2000'),
            ('Top venues since 2010', 'from 2010 onward'),
            ('Top venues from 2000 to 2010', 'from 2000 to 2010'),
            ('Top authors before 2010', 'through 2009'),
        ):
            with self.subTest(question=question):
                answer = self.ask(question)
                self.assertEqual(answer['status'], 'answered', answer)
                self.assertIn(interval, answer['answer'].splitlines()[0])
        self.assertEqual(self.ask('Top venues')['answer'].splitlines()[0],
                         'Top venues by verified DBLP publication count:')

    def test_assistant_does_not_drop_a_condition_from_a_ranking(self):
        for question in ('Top authors', 'Which authors have the most papers?', 'Top 10 venues by publications', 'Which venues have the most papers?',
                         'Please show me the top researchers from 2015 to 2017'):
            with self.subTest(question=question):
                self.assertEqual(self.ask(question)['status'], 'answered')
        for question in ('Top authors in graph neural networks', 'Who are the top authors at Unknown Venue?', 'Top venues for vision'):
            with self.subTest(question=question):
                self.assertNotEqual(self.ask(question)['status'], 'answered')

    def test_assistant_understands_largest_venues_and_most_productive_authors(self):
        for question, expected in (('Largest venues', 'Top venues'), ('Biggest venues', 'Top venues'),
                                   ('Most productive authors', 'Top authors'),
                                   ('Most productive researchers', 'Top authors')):
            with self.subTest(question=question):
                answer = self.ask(question)
                self.assertEqual(answer['status'], 'answered', answer)
                self.assertEqual(answer['answer'], self.ask(expected)['answer'])
                self.assertEqual(answer['calculations'], self.ask(expected)['calculations'])
        for question, limit in (('5 largest venues', 5), ('3 biggest venues', 3),
                                ('2 most productive authors', 2), ('4 most productive researchers', 4)):
            with self.subTest(question=question):
                answer = self.ask(question)
                self.assertEqual(answer['status'], 'answered', answer)
                self.assertEqual(answer['calculations'][0]['filters']['limit'], limit)
                self.assertLessEqual(len(answer['sources']), limit)
        answer = self.ask('Largest venues in 2000')
        self.assertEqual(answer['status'], 'answered', answer)
        filters = answer['calculations'][0]['filters']
        self.assertEqual(filters['year_from_inclusive'], 2000)
        self.assertEqual(filters['year_to_inclusive'], 2000)
        self.assertIn('1 publication', answer['answer'])
        for question in ('Largest venues about databases', 'Most productive authors about databases'):
            with self.subTest(question=question):
                self.assertNotEqual(self.ask(question)['status'], 'answered')

    def test_assistant_counts_papers_in_the_dataset(self):
        for question, count, filters in (
            ('How many papers are in the database?', 9, {}),  # includes the undated paper
            ('How many publications are stored?', 9, {}),
            ('How many DBLP papers are stored in the corpus?', 9, {}),
            ('How many papers does DBLP have?', 9, {}),
            ('How many papers does the database contain?', 9, {}),
            (f'How many papers were published in {self.end}?', 2,
             {'year_from_inclusive': self.end, 'year_to_inclusive': self.end}),
            (f'How many papers were there in {self.end}?', 2,
             {'year_from_inclusive': self.end, 'year_to_inclusive': self.end}),
            (f'How many papers were published between {self.start} and {self.end}?', 4,
             {'year_from_inclusive': self.start, 'year_to_inclusive': self.end}),
            ('How many publications were there before 2000?', 0, {'year_to_inclusive': 1999}),
            (f'How many papers since {self.end}?', 4, {'year_from_inclusive': self.end}),
        ):
            with self.subTest(question=question):
                answer = self.ask(question)
                self.assertEqual(answer['status'], 'answered', answer)
                self.assertIn(f'contains {count} publication records', answer['answer'])
                calculation = answer['calculations'][0]
                self.assertEqual(calculation['result']['publication_count'], count)
                self.assertEqual(calculation['filters'], filters)
                for year in filters.values():
                    self.assertIn(str(year), answer['answer'])

        self.assertNotEqual(self.ask('How many papers were published in 2020 about search?')['status'], 'answered')

    def test_assistant_counts_project_topics(self):
        total = len(self.get('/api/topics'))
        for question in ('How many topics are there?', 'How many topics are in the database?'):
            with self.subTest(question=question):
                answer = self.ask(question)
                self.assertEqual(answer['status'], 'answered', answer)
                self.assertEqual(answer['calculations'][0]['result']['topic_count'], total)
                self.assertIn(f'{total} topics', answer['answer'])
                self.assertIn('words in paper titles', answer['answer'])
                self.assertIn('DBLP does not record topics', answer['answer'])

    def test_assistant_lists_largest_topics(self):
        with duckdb.connect(str(self.use_fixture_copy())) as db:
            db.executemany(
                'INSERT INTO topics(topic_id, topic_name, category, description, publication_count) '
                'VALUES (?, ?, ?, ?, ?)',
                [(10 + i, f'Topic {chr(65 + i)}', 'Test', 'Test topic', 20 - i) for i in range(7)]
                + [(30, 'Tied Topic', 'Test', 'Test topic', 8)])
        page = self.get('/api/topics?sort=publication_count&order=desc&limit=10')
        expected = [(topic['topic_name'], topic['publication_count']) for topic in page]
        self.assertEqual(len(expected), 10)
        self.assertEqual(expected[-2:], [('Computer Vision', 8), ('Tied Topic', 8)])

        for question in ('Top topics', 'Largest topics'):
            with self.subTest(question=question):
                answer = self.ask(question)
                self.assertEqual(answer['status'], 'answered', answer)
                rows = answer['calculations'][0]['result']['topics']
                self.assertEqual([(row['topic_name'], row['publication_count']) for row in rows],
                                 expected)
                self.assertEqual([source['id'] for source in answer['sources']],
                    [topic['topic_id'] for topic in page])
                self.assertTrue(all(source['kind'] == 'topic' for source in answer['sources']))
                for index, (name, count) in enumerate(expected, 1):
                    self.assertIn(f'{index}. {name} — {count:,} papers', answer['answer'])
                self.assertIn('matched from words in paper titles', answer['answer'])
                self.assertIn('DBLP does not record topics', answer['answer'])

        for question in ('Top 5 topics', 'Top five topics'):
            with self.subTest(question=question):
                answer = self.ask(question)
                self.assertEqual(answer['status'], 'answered', answer)
                calculation = answer['calculations'][0]
                self.assertEqual(calculation['filters']['limit'], 5)
                self.assertEqual(
                    [(row['topic_name'], row['publication_count'])
                     for row in calculation['result']['topics']],
                    expected[:5])

        for question in ('Top topics about databases', 'Top topics in 2000', 'Top venues by topic',
                         'Top authors per topic', 'Papers per year by topic'):
            with self.subTest(question=question):
                self.assertNotEqual(self.ask(question)['status'], 'answered')

    def test_assistant_counts_researchers_and_venues_in_the_dataset(self):
        overview = self.get('/api/overview')
        for question, entity, total in (
            ('How many researchers are there?', 'author', overview['total_authors']),
            ('How many authors are in the database?', 'author', overview['total_authors']),
            ('How many DBLP authors does this dataset contain?', 'author', overview['total_authors']),
            ('How many venues are there?', 'venue', overview['total_venues']),
            ('How many venues are stored in DBLP?', 'venue', overview['total_venues']),
            ('Please tell me how many venues?', 'venue', overview['total_venues']),
        ):
            with self.subTest(question=question):
                answer = self.ask(question)
                self.assertEqual(answer['status'], 'answered', answer)
                self.assertIn(f'{total:,} {entity}', answer['answer'])
                calculation = answer['calculations'][0]
                self.assertEqual(calculation['result'][f'{entity}_count'], total)
                self.assertEqual(calculation['filters'], {})
                self.assertIn('COUNT(*)', calculation['description'])
        # A total is a count of stored records, including equal names and unused venues.
        self.assertEqual((overview['total_authors'], overview['total_venues']), (5, 3))

    def test_assistant_does_not_ignore_conditions_in_entity_count_questions(self):
        for question in ('How many researchers are there in Berlin?',
                         'How many authors are in the database in 2020?',
                         'How many venues are there with more than 5 papers?',
                         'How many researchers are there in VLDB?'):
            with self.subTest(question=question):
                answer = self.ask(question)
                self.assertFalse(any(
                    key in calculation['result'] and calculation['filters'] == {}
                    for calculation in answer['calculations'] for key in ('author_count', 'venue_count')
                ), answer)

    def test_assistant_counts_only_the_requested_paper_type(self):
        with duckdb.connect(str(self.use_fixture_copy())) as db:
            db.execute("INSERT INTO publications VALUES (10, 2000, 1, 'inproceedings', 'A talk', NULL), "
                       "(11, 2000, 1, 'proceedings', 'The proceedings', NULL), "
                       "(12, NULL, 1, 'inproceedings', 'Undated talk', NULL)")

        for question, label, record_type, count, years in (
            ('How many conference papers are in the dataset?', 'conference', 'inproceedings', 2, {}),
            ('How many journal papers are in the database in 2000?', 'journal', 'article', 1,
             {'year_from_inclusive': 2000, 'year_to_inclusive': 2000}),
            ('How many Conference publications were published before 2000?', 'conference', 'inproceedings', 0,
             {'year_to_inclusive': 1999}),
        ):
            with self.subTest(question=question):
                answer = self.ask(question)
                self.assertEqual(answer['status'], 'answered', answer)
                self.assertIn(f"{count} {label} paper{'s' if count != 1 else ''}", answer['answer'])
                calculation = answer['calculations'][0]
                self.assertIn(label, calculation['description'])
                self.assertEqual(calculation['filters'], {'type': record_type, **years})
                self.assertEqual(calculation['result']['publication_count'], count)

        for question in ('How many important papers are in the dataset?',
                         'How many conference papers about search are in the database?'):
            with self.subTest(question=question):
                self.assertNotEqual(self.ask(question)['status'], 'answered')

    def test_paper_count_of_a_venue(self):
        for question in ('How many papers did New Venue publish?', 'How many papers in New Venue?',
                         'How many papers were published in New Venue?', 'How many papers does New Venue have?'):
            with self.subTest(question=question):
                answer = self.ask(question)
                self.assertEqual(answer['status'], 'answered')
                self.assertTrue(answer['answer'].startswith('New Venue has 4 distinct DBLP publications.'), answer['answer'])
                self.assertEqual(answer['sources'][0]['kind'], 'venue')
        self.assertIn(f'New Venue has 1 distinct DBLP publication in {self.end}.', self.ask(f'How many papers in New Venue in {self.end}?')['answer'])
        self.assertIn('New Researcher has 4 distinct', self.ask('How many papers did New Researcher publish?')['answer'])
        self.assertEqual(self.ask('How many papers did Nobody Known publish?')['status'], 'not_found')
        # "How many papers by X" reads the same as "Number of papers by X".
        self.assertEqual(self.ask('How many papers by New Researcher?')['answer'],
                         self.ask('Number of papers by New Researcher?')['answer'])
        self.assertEqual(
            self.ask(f'How many publications by New Researcher in {self.end}?')['answer'],
            self.ask(f'Number of papers by New Researcher in {self.end}?')['answer'])

    def test_paper_count_year_ranges(self):
        for question, sentence in (
            (f'How many papers did New Researcher publish since {self.end}?',
             f'New Researcher has 4 distinct DBLP publications from {self.end} onward.'),
            (f'How many papers in New Venue before {self.end}?',
             f'New Venue has 1 distinct DBLP publication through {self.end - 1}.'),
            (f'How many papers did New Researcher publish in New Venue from {self.start} to {self.end}?',
             f'New Researcher has 1 distinct DBLP publication in New Venue from {self.start} to {self.end}.'),
        ):
            with self.subTest(question=question):
                answer = self.ask(question)
                self.assertEqual(answer['status'], 'answered', answer)
                self.assertIn(sentence, answer['answer'])
                self.assertNotIn('..', answer['answer'])

    def test_assistant_recognizes_collaborator_questions(self):
        expected = self.ask('Who collaborated with New Researcher?')
        self.assertEqual(expected['status'], 'answered', expected)
        for question in ('Who worked with New Researcher?',
                         'Who has worked with New Researcher?',
                         'Who did New Researcher write with?',
                         'Who has coauthored with New Researcher?',
                         'Who are the coauthors of New Researcher?',
                         'Show the coauthors of New Researcher',
                         'Show collaborators of New Researcher',
                         'Show me coauthors of New Researcher',
                         'Show me the collaborators of New Researcher',
                         'List the coauthors of New Researcher',
                         'List collaborators of New Researcher',
                         'Collaborators of New Researcher'):
            with self.subTest(question=question):
                answer = self.ask(question)
                self.assertEqual(answer['answer'], expected['answer'])
                self.assertEqual(answer['sources'], expected['sources'])
                self.assertEqual(answer['calculations'], expected['calculations'])

    def test_assistant_understands_top_and_closest_coauthors(self):
        expected = self.ask('Coauthors of New Researcher')
        self.assertEqual(expected['status'], 'answered', expected)
        for question in ('Top coauthors of New Researcher',
                         'Closest coauthors of New Researcher',
                         'Top collaborators of New Researcher',
                         'Closest collaborators of New Researcher'):
            with self.subTest(question=question):
                answer = self.ask(question)
                self.assertEqual(answer['answer'], expected['answer'])
                self.assertEqual(answer['sources'], expected['sources'])
                self.assertEqual(answer['calculations'], expected['calculations'])

    def test_assistant_top_coauthors_limits_the_list(self):
        with duckdb.connect(str(self.use_fixture_copy())) as db:
            db.executemany('INSERT INTO authors VALUES (?, ?)',
                           [(30 + i, f'Collaborator {i}') for i in range(6)])
            db.executemany('INSERT INTO publication_authors VALUES (4, ?)',
                           [(30 + i,) for i in range(6)])
        full = self.ask('Top coauthors of New Researcher')
        self.assertEqual(full['status'], 'answered', full)
        self.assertEqual(len(full['calculations'][0]['result']['collaborators']), 7)
        for question in ('Top 5 coauthors of New Researcher',
                         '5 closest coauthors of New Researcher',
                         'Five closest coauthors of New Researcher',
                         'The top 5 coauthors of New Researcher',
                         'Who are the 5 closest coauthors of New Researcher?',
                         'Closest five coauthors of New Researcher'):
            with self.subTest(question=question):
                five = self.ask(question)
                self.assertEqual(five['status'], 'answered', five)
                listed = five['answer'].splitlines()[1:-1]
                self.assertEqual(len(listed), 5)
                self.assertEqual(listed, full['answer'].splitlines()[1:6])
                self.assertEqual(five['calculations'][0]['result']['collaborators'],
                                 full['calculations'][0]['result']['collaborators'][:5])

    def test_coauthors_by_year(self):
        with duckdb.connect(str(self.use_fixture_copy())) as db:
            db.execute("UPDATE authors SET name='Example Author' WHERE author_id=1")
            db.execute('INSERT INTO publication_authors VALUES (4, 3), (8, 3)')
        for period, label, counts in (
            ('', '', [(2, 2), (3, 2)]),
            (f' since {self.start}', f'from {self.start} onward', [(2, 1), (3, 1)]),
            (f' in {self.end}', f'in {self.end}', [(3, 1)]),
            (f' from {self.start - 1} to {self.start}', f'from {self.start - 1} to {self.start}', [(2, 2)]),
            (' in 1990', 'in 1990', []),
        ):
            with self.subTest(period=period):
                answer = self.ask(f'Coauthors of Example Author{period}?')
                self.assertEqual(answer['status'], 'answered', answer)
                self.assertIn(label, answer['answer'])
                rows = answer['calculations'][0]['result']['collaborators']
                self.assertEqual([(r['author_id'], r['shared_publications']) for r in rows], counts)

    def test_assistant_counts_distinct_coauthors_beyond_ranking_limit(self):
        with duckdb.connect(str(self.use_fixture_copy())) as db:
            # Author 1 already shares paper 4 with author 3. Add a second shared
            # paper and eleven new coauthors, including two with the same name.
            db.execute('INSERT INTO publication_authors VALUES (5, 1)')
            db.executemany('INSERT INTO authors VALUES (?, ?)',
                           [(i, 'Guest' if i < 12 else f'Guest {i}') for i in range(10, 21)])
            db.executemany('INSERT INTO publication_authors VALUES (5, ?)', [(i,) for i in range(10, 21)])
        for term in ('coauthors', 'collaborators'):
            answer = self.ask(f'How many {term} does New Researcher have?')
            self.assertEqual(answer['status'], 'answered', answer)
            self.assertIn('12 distinct coauthors', answer['answer'])
            self.assertEqual(answer['sources'][0]['href'], '/authors/3')
            self.assertEqual(answer['calculations'][0]['result']['coauthor_count'], 12)

    def test_author_distinct_venue_count(self):
        with duckdb.connect(str(self.use_fixture_copy())) as db:
            db.execute('UPDATE publications SET venue_id=NULL WHERE publication_id=6')
        for question in ('How many venues has New Researcher published in?',
                         'In how many venues did New Researcher publish?'):
            answer = self.ask(question)
            self.assertEqual(answer['status'], 'answered', answer)
            self.assertEqual(answer['calculations'][0]['result']['venue_count'], 2)
        self.assertEqual(self.ask('In how many venues did Missing Person publish?')['status'], 'not_found')

    def test_assistant_coauthor_count_requires_one_author(self):
        solo = self.ask('How many coauthors does Solo Researcher have?')
        self.assertIn('0 distinct coauthors', solo['answer'])
        for name, status in [('Unknown Person', 'not_found'), ('Same Name', 'ambiguous')]:
            self.assertEqual(self.ask(f'How many coauthors does {name} have?')['status'], status)

    def test_assistant_formats_each_collaborator_count(self):
        with duckdb.connect(str(self.use_fixture_copy())) as db:
            db.execute("UPDATE authors SET name='Example Author 0001' WHERE author_id=1")

        offline = self.ask('Who are the coauthors of Example Author 0001?')
        plan = {'intent': 'collaborator_ranking', 'slots': {'author': 'Example Author 0001'}}
        with patch('backend.app.routes.assistant.interpret_database_question', return_value=None), \
             patch('backend.app.routes.assistant.interpret_question', return_value=plan) as interpret:
            interpreted = self.ask('List the people writing with Example Author 0001')
            interpret.assert_called_once()
        for route, answer in [('offline', offline), ('interpreted', interpreted)]:
            with self.subTest(route=route):
                self.assertEqual(answer['status'], 'answered', answer)
                self.assertEqual(answer['answer'].splitlines()[1:3], [
                    '1. Same Name — 2 shared publications',
                    '2. New Researcher — 1 shared publication',
                ])

    def test_assistant_counts_shared_papers(self):
        with duckdb.connect(str(self.use_fixture_copy())) as db:
            db.execute("UPDATE authors SET name='Example Author 0001' WHERE author_id=1")

        pair = 'New Researcher and Example Author 0001'
        for question in (f'Did {pair} publish together?',
                         f'How many papers did {pair} write together?',
                         f'How many publications did {pair} coauthor?',
                         f'How many papers have {pair} written together?'):
            with self.subTest(question=question):
                answer = self.ask(question)
                self.assertEqual(answer['status'], 'answered', answer)
                self.assertEqual(answer['calculations'][0]['result']['shared_count'], 1)
                self.assertEqual(answer['calculations'][0]['filters']['author_ids'], [3, 1])

    def test_assistant_filters_shared_papers_by_year(self):
        with duckdb.connect(str(self.use_fixture_copy())) as db:
            db.execute("UPDATE authors SET name='Example Author 0001' WHERE author_id=1")
            db.execute('INSERT INTO publication_authors VALUES (1,3), (2,3), (2,3)')

        pair = 'New Researcher and Example Author 0001'
        for question, years, phrase, ids in (
            (f'How many papers did {pair} write together since {self.start - 1}?',
             {'year_from_inclusive': self.start - 1}, f'from {self.start - 1} onward', [4, 2]),
            (f'How many publications did {pair} coauthor in 2000?',
             {'year_from_inclusive': 2000, 'year_to_inclusive': 2000}, 'in 2000', [1]),
            (f'Papers shared by {pair} before {self.end}',
             {'year_to_inclusive': self.end - 1}, f'through {self.end - 1}', [2, 1]),
            (f'Shared publications of {pair} between {self.start} and {self.end - 1}?',
             {'year_from_inclusive': self.start, 'year_to_inclusive': self.end - 1},
             f'from {self.start} to {self.end - 1}', []),
        ):
            with self.subTest(question=question):
                answer = self.ask(question)
                self.assertEqual(answer['status'], 'answered', answer)
                self.assertIn(f' {phrase}.', answer['answer'])
                calc = answer['calculations'][0]
                self.assertEqual({k: v for k, v in calc['filters'].items() if k.startswith('year_')}, years)
                self.assertEqual(calc['result']['shared_count'], len(ids))
                self.assertEqual([p['publication_id'] for p in calc['result']['publications']], ids)
                self.assertEqual([s['id'] for s in answer['sources'] if s['kind'] == 'paper'], ids)

    def test_assistant_accepts_shared_paper_wording(self):
        with duckdb.connect(str(self.use_fixture_copy())) as db:
            db.execute("UPDATE authors SET name='Example Author 0001' WHERE author_id=1")
        pair = 'New Researcher and Example Author 0001'
        expected = self.ask(f'How many papers did {pair} write together?')
        for noun in ('papers', 'publications'):
            for question in (f'{noun.title()} shared by {pair}', f'Shared {noun} of {pair}?'):
                with self.subTest(question=question):
                    answer = self.ask(question)
                    for field in ('status', 'answer', 'sources', 'calculations'):
                        self.assertEqual(answer[field], expected[field], question)

        missing = self.ask('How many papers did New Researcher and Nobody Known write together?')
        for question in ('Papers shared by New Researcher and Nobody Known',
                         'Shared publications of New Researcher and Nobody Known'):
            with self.subTest(question=question):
                answer = self.ask(question)
                for field in ('status', 'answer', 'sources', 'calculations'):
                    self.assertEqual(answer[field], missing[field], question)

    def test_assistant_counts_papers_with_another_author(self):
        with duckdb.connect(str(self.use_fixture_copy())) as db:
            db.execute("UPDATE authors SET name='Example Author 0001' WHERE author_id=1")

        for suffix in ('?', f' in {self.end}?', ' between 2000 and 2005?'):
            expected = self.ask('How many papers did New Researcher and Example Author 0001 write together' + suffix)
            for question in ('How many papers does New Researcher have with Example Author 0001',
                             'How many publications did New Researcher write with Example Author 0001'):
                with self.subTest(question=question, suffix=suffix):
                    answer = self.ask(question + suffix)
                    self.assertEqual(answer['status'], 'answered', answer)
                    for field in ('answer', 'sources', 'calculations'):
                        self.assertEqual(answer[field], expected[field])

        for question in ('How many papers does New Researcher have with Nobody Known in 2005?',
                         'How many papers did Nobody Known write with New Researcher?'):
            with self.subTest(question=question):
                answer = self.ask(question)
                self.assertEqual(answer['status'], 'not_found')
                self.assertIn('“Nobody Known”', answer['answer'])

    def test_assistant_uses_the_singular_for_one_publication(self):
        self.addCleanup(_answer_cache.clear)
        with duckdb.connect(str(self.use_fixture_copy())) as db:
            db.execute("UPDATE authors SET name='Example Author 0001' WHERE author_id=1")
        pair = {'author_a': 'New Researcher', 'author_b': 'Example Author 0001'}
        for count, plural in ((0, 's'), (1, ''), (2, 's'), (1234, 's')):
            counted = tools.Evidence('publication_count', {'publication_count': count}, 'count', {})
            shared = tools.Evidence('shared_publications', {'shared_count': count, 'publications': []}, 'count', {})
            with self.subTest(count=count), \
                 patch('backend.app.routes.assistant.tools.publication_count', return_value=counted), \
                 patch('backend.app.routes.assistant.tools.shared_publications', return_value=shared):
                _answer_cache.clear()
                text = self.ask('How many papers in New Venue?')['answer']
                self.assertEqual(text, f'New Venue has {count:,} distinct DBLP publication{plural}.')
                text = self.ask('Compare authors New Researcher and Example Author 0001')['answer']
                self.assertEqual(text, f'New Researcher: {count:,} distinct publication{plural}; '
                                       f'Example Author 0001: {count:,} distinct publication{plural}.')
                sentence = f'share {count:,} distinct DBLP publication record{plural}. '
                text = self.ask('Did New Researcher and Example Author 0001 publish together?')['answer']
                self.assertIn(sentence, text)
                interpreted = _execute_interpreted_plan({'intent': 'coauthor_pair', 'slots': pair})
                self.assertIn(sentence, interpreted.answer)

    def test_compare_with_year_filters(self):
        for names in ('New Researcher and Solo Researcher', 'New Venue vs. Test Journal'):
            for period, start, end in (('since 2000', 2000, None), ('in 2005', 2005, 2005),
                                       ('in the 1990s', 1990, 1999), ('2000-2005', 2000, 2005),
                                       ('from 2000 to 2005', 2000, 2005)):
                with self.subTest(names=names, period=period):
                    answer = self.ask(f'Compare {names} {period}?')
                    self.assertEqual(answer['status'], 'answered', answer)
                    calc = answer['calculations'][0]
                    self.assertEqual(calc['filters']['year_from_inclusive'], start)
                    self.assertEqual(calc['filters'].get('year_to_inclusive'), end)
                    if start == 2000 and end == 2005:
                        expected = [0, 1] if 'Venue' in names else [0, 0]
                        self.assertEqual(calc['result']['counts'], expected)

    def test_assistant_compares_names_without_their_kind(self):
        with duckdb.connect(str(self.use_fixture_copy())) as db:
            db.execute("UPDATE authors SET name='Example Author 0001' WHERE author_id=1")
            # A name of both kinds is clear when the other name has only one.
            db.execute("INSERT INTO authors VALUES (20, 'Test Journal')")

        for kind, names, ids in (('venues', 'New Venue and Test Journal', [2, 1]),
                                 ('venues', 'New Venue vs. Test Journal from 2000 to 2001', [2, 1]),
                                 ('authors', 'New Researcher and Example Author 0001', [3, 1]),
                                 ('researchers', 'New Researcher vs Example Author 0001?', [3, 1])):
            with self.subTest(names=names):
                expected = self.ask(f"Compare {'authors' if kind == 'researchers' else kind} {names}")
                self.assertEqual(expected['status'], 'answered', expected)
                self.assertEqual(expected['calculations'][0]['filters']['entity_ids'], ids)
                for question in (f'Compare {names}', f'Compare {kind} {names}'):
                    answer = self.ask(question)
                    for field in ('status', 'answer', 'sources', 'calculations'):
                        self.assertEqual(answer[field], expected[field], question)

    def test_assistant_names_the_missing_side_of_a_comparison(self):
        for known in ('New Venue', 'New Researcher'):
            for names in (f'{known} and Nobody Known', f'Nobody Known and {known}'):
                with self.subTest(names=names):
                    answer = self.ask(f'Compare {names}')
                    self.assertEqual(answer['status'], 'not_found', answer)
                    self.assertIn('“Nobody Known”', answer['answer'])
                    self.assertNotIn(known, answer['answer'])
                    self.assertEqual(answer['calculations'][0]['filters']['exact_value'], 'Nobody Known')

    def test_assistant_does_not_guess_what_to_compare(self):
        with duckdb.connect(str(self.use_fixture_copy())) as db:
            db.execute("INSERT INTO venues VALUES (20, 'New Researcher'), (21, 'Solo Researcher')")

        names = 'New Researcher and Solo Researcher'
        answer = self.ask(f'Compare {names}')
        self.assertEqual(answer['status'], 'ambiguous', answer)
        for kind, ids in (('authors', [3, 4]), ('venues', [20, 21])):
            self.assertIn(f'“Compare {kind} {names}”', answer['answer'])
            chosen = self.ask(f'Compare {kind} {names}')
            self.assertEqual(chosen['status'], 'answered', chosen)
            self.assertEqual(chosen['calculations'][0]['filters']['entity_ids'], ids)

        mixed = self.ask('Compare New Venue and 100% Literal')
        self.assertEqual(mixed['status'], 'outside_scope')
        self.assertIn('One of these names is an author and the other is a venue', mixed['answer'])

    def test_assistant_identifies_only_the_missing_coauthor(self):
        for question in ('How many papers did Nobody Known and New Researcher write together?',
                         'How many publications did New Researcher and Nobody Known coauthor?'):
            with self.subTest(question=question):
                answer = self.ask(question)
                self.assertEqual(answer['status'], 'not_found')
                self.assertIn('Nobody Known', answer['answer'])
                self.assertNotIn('New Researcher', answer['answer'])
                self.assertEqual(answer['calculations'][0]['filters']['exact_value'], 'Nobody Known')

    def test_assistant_counts_one_venue_with_and_in_its_name(self):
        with duckdb.connect(str(self.use_fixture_copy())) as db:
            db.execute("UPDATE venues SET name='Research and Development' WHERE venue_id=2")
        answer = self.ask('How many papers did Research and Development publish?')
        self.assertEqual(answer['status'], 'answered', answer)
        self.assertEqual(answer['sources'][0]['kind'], 'venue')
        self.assertEqual(answer['calculations'][0]['result']['publication_count'], 4)

    def test_assistant_counts_author_papers_at_one_venue(self):
        question = 'How many papers did New Researcher publish in New Venue'
        for suffix, count in [('?', 3), (f' in {self.end}?', 1), (' in 2000?', 0)]:
            with self.subTest(suffix=suffix):
                answer = self.ask(question + suffix)
                self.assertEqual(answer['status'], 'answered', answer)
                self.assertIn('New Researcher', answer['answer'])
                self.assertIn('New Venue', answer['answer'])
                self.assertEqual([s['href'] for s in answer['sources']], ['/authors/3', '/venues/2'])
                calc = answer['calculations'][0]
                self.assertEqual(calc['result']['publication_count'], count)
                self.assertEqual(calc['filters']['venue_id'], 2)

    def test_author_venue_counts_accept_have_in(self):
        for suffix in ('?', f' in {self.end}?'):
            with self.subTest(suffix=suffix):
                expected = self.ask('How many papers did New Researcher publish in New Venue' + suffix)
                answer = self.ask('How many papers does New Researcher have in New Venue' + suffix)
                self.assertEqual(answer['status'], 'answered', answer)
                self.assertEqual(answer['answer'], expected['answer'])
                self.assertEqual(answer['calculations'], expected['calculations'])

        missing = self.ask('How many papers does Unknown Person have in New Venue?')
        self.assertEqual(missing['status'], 'not_found')
        self.assertIn('“Unknown Person”', missing['answer'])

    def test_author_venue_counts_accept_published_and_by_phrases(self):
        for suffix, count in (('', 3), (f' in {self.end}', 1), (' in 2000', 0)):
            expected = self.ask('How many papers did New Researcher publish in New Venue' + suffix + '?')
            self.assertEqual(expected['status'], 'answered', expected)
            for question in (
                    'How many papers has New Researcher published in New Venue',
                    'Number of papers by New Researcher in New Venue',
                    'Papers by New Researcher in New Venue'):
                with self.subTest(question=question, suffix=suffix):
                    actual = self.ask(question + suffix + '?')
                    for key in ('status', 'answer', 'sources', 'calculations'):
                        self.assertEqual(actual[key], expected[key])
                    self.assertEqual(actual['calculations'][0]['result']['publication_count'], count)

        expected = self.ask(f'How many papers did New Researcher publish in New Venue in {self.end}?')
        for question in (
                f'How many papers has New Researcher published in {self.end} in New Venue?',
                f'Papers by New Researcher in {self.end} in New Venue?'):
            with self.subTest(question=question):
                actual = self.ask(question)
                for key in ('status', 'answer', 'sources', 'calculations'):
                    self.assertEqual(actual[key], expected[key])

        for question, missing in (
                ('How many papers has Unknown Person published in New Venue?', 'Unknown Person'),
                ('Number of papers by Unknown Person in New Venue?', 'Unknown Person'),
                ('Papers by New Researcher in Unknown Venue?', 'Unknown Venue')):
            with self.subTest(question=question):
                answer = self.ask(question)
                self.assertEqual(answer['status'], 'not_found')
                self.assertIn(f'“{missing}”', answer['answer'])

    def test_author_venue_by_phrases_preserve_author_only_queries(self):
        for year in (2005, self.end):
            expected = self.ask(f'How many papers did New Researcher publish in {year}?')
            actual = self.ask(f'Papers by New Researcher in {year}?')
            self.assertEqual(expected['status'], 'answered', expected)
            for key in ('status', 'answer', 'sources', 'calculations'):
                self.assertEqual(actual[key], expected[key])
            self.assertEqual([s['href'] for s in actual['sources']], ['/authors/3'])

        # The entire text can also be an exact author name.
        with duckdb.connect(str(self.use_fixture_copy())) as db:
            db.execute("INSERT INTO authors VALUES (20, 'Researcher in Residence')")
        actual = self.ask('Papers by Researcher in Residence?')
        self.assertEqual(actual['status'], 'answered', actual)
        self.assertEqual([s['href'] for s in actual['sources']], ['/authors/20'])

    def test_author_venue_count_accepts_year_before_or_after_venue(self):
        for period, count, bounds in (
                (f'in {self.end}', 1, {'year_from_inclusive': self.end, 'year_to_inclusive': self.end}),
                (f'between {self.start} and {self.end}', 1,
                 {'year_from_inclusive': self.start, 'year_to_inclusive': self.end}),
                (f'since {self.end}', 3, {'year_from_inclusive': self.end}),
                (f'in {self.start}–{self.end}', 1,
                 {'year_from_inclusive': self.start, 'year_to_inclusive': self.end})):
            with self.subTest(period=period):
                expected = self.ask(f'How many papers did New Researcher publish in New Venue {period}?')
                self.assertEqual(expected['status'], 'answered', expected)
                actual = self.ask(f'How many papers did New Researcher publish {period} in New Venue?')
                for key in ('status', 'answer', 'sources', 'calculations'):
                    self.assertEqual(actual[key], expected[key])
                self.assertEqual([s['href'] for s in actual['sources']], ['/authors/3', '/venues/2'])
                self.assertEqual(actual['calculations'][0]['result']['publication_count'], count)
                self.assertEqual(actual['calculations'][0]['filters'], {'entity_id': 3, 'venue_id': 2, **bounds})

    def test_author_venue_count_does_not_use_years_in_venue_names(self):
        path = self.use_fixture_copy()
        for name in ('2005 Workshop', 'Workshop in 2005 Proceedings', 'Workshop in 2005'):
            with self.subTest(venue=name):
                # Also retain a distinct shorter name, so the literal trailing
                # year is not mistaken for a filter on a different venue.
                with duckdb.connect(str(path)) as db:
                    db.execute('UPDATE venues SET name = ? WHERE venue_id = 2', (name,))
                    db.execute("UPDATE venues SET name = 'Workshop' WHERE venue_id = 3")
                clear_cache()
                _answer_cache.clear()
                for question, count, bounds in (
                    (f'How many papers did New Researcher publish in {name}?', 3, {}),
                    (f'How many papers did New Researcher publish in {name} in {self.end}?', 1,
                     {'year_from_inclusive': self.end, 'year_to_inclusive': self.end}),
                    (f'How many papers did New Researcher publish in {self.end} in {name}?', 1,
                     {'year_from_inclusive': self.end, 'year_to_inclusive': self.end}),
                ):
                    with self.subTest(question=question):
                        answer = self.ask(question)
                        self.assertEqual(answer['status'], 'answered', answer)
                        self.assertEqual([s['href'] for s in answer['sources']], ['/authors/3', '/venues/2'])
                        self.assertEqual(answer['calculations'][0]['result']['publication_count'], count)
                        self.assertEqual(answer['calculations'][0]['filters'], {'entity_id': 3, 'venue_id': 2, **bounds})

    def test_assistant_resolves_author_and_venue_separately(self):
        for author, venue, missing in [('Unknown Person', 'New Venue', 'Unknown Person'),
                                       ('New Researcher', 'Unknown Venue', 'Unknown Venue')]:
            answer = self.ask(f'How many papers did {author} publish in {venue}?')
            self.assertEqual(answer['status'], 'not_found')
            self.assertIn(f'“{missing}”', answer['answer'])
        answer = self.ask('How many papers did Same Name publish in New Venue?')
        self.assertEqual(answer['status'], 'ambiguous')

    def test_assistant_lists_the_newest_papers_of_a_researcher(self):
        with duckdb.connect(str(self.use_fixture_copy())) as db:
            # Eleven older papers, so the list has to stop at ten. One names the author twice.
            db.executemany("INSERT INTO publications VALUES (?, ?, 1, 'article', ?, ?)",
                           [(n, 1960 + n, f'Older Paper {n}', f'conf/test/p{n}') for n in range(20, 31)])
            db.executemany('INSERT INTO publication_authors VALUES (?, 3)', [(n,) for n in (*range(20, 31), 30, 8)])

        expected = self.ask('Latest papers by New Researcher')
        self.assertEqual(expected['status'], 'answered', expected)
        self.assertEqual(expected['answer'].splitlines()[1:-1], [
            f'1. Autonomous Robotics and Navigation ({self.end + 2})',
            f'2. Future Advances in Machine Learning ({self.end + 1})',
            f'3. Cybersecurity Intrusion Detection Systems ({self.end})',
            f'4. Blockchain Smart Contracts and Consensus ({self.end})',
            *(f'{i}. Older Paper {n} ({1960 + n})' for i, n in enumerate(range(30, 24, -1), 5))])
        self.assertEqual([source['href'] for source in expected['sources']],
                         ['/authors/3', *(f'/papers/{n}' for n in (7, 6, 4, 5, *range(30, 24, -1)))])
        # The page repeats every line with its records unless all lines cite the same ones.
        self.assertEqual(len({tuple(claim['source_refs']) for claim in expected['claims']}), 1)

        for question in ('Newest papers by New Researcher', 'Recent papers by New Researcher?',
                         'most recent publications by “New Researcher”', 'What are the latest papers by New Researcher?',
                         'Show me the newest papers by New Researcher', 'List recent publications by New Researcher.'):
            with self.subTest(question=question):
                answer = self.ask(question)
                for field in ('status', 'answer', 'sources', 'calculations'):
                    self.assertEqual(answer[field], expected[field], question)

    def test_assistant_lists_the_newest_papers_in_a_venue(self):
        with duckdb.connect(str(self.use_fixture_copy())) as db:
            db.executemany("INSERT INTO publications VALUES (?, ?, 3, 'article', ?, ?)",
                           [(n, 2000 + n // 2, f'Paper {n}', f'conf/test/p{n}') for n in range(20, 32)])
            db.execute("INSERT INTO publications VALUES (32, NULL, 3, 'article', 'Undated', 'conf/test/p32')")

        for question in ('Newest papers in Empty Venue', 'Latest papers in Empty Venue?'):
            with self.subTest(question=question):
                answer = self.ask(question)
                self.assertEqual(answer['status'], 'answered', answer)
                expected = [30, 31, 28, 29, 26, 27, 24, 25, 22, 23]
                self.assertEqual([s['href'] for s in answer['sources']],
                                 ['/venues/3', *(f'/papers/{n}' for n in expected)])
                self.assertEqual(answer['answer'].splitlines()[1:-1],
                                 [f'{i}. Paper {n} ({2000 + n // 2})' for i, n in enumerate(expected, 1)])
        self.assertEqual(self.ask('Newest papers in Atlantis')['status'], 'not_found')

    def test_newest_venue_papers_filter_only_the_trailing_period(self):
        with duckdb.connect(str(self.use_fixture_copy())) as db:
            db.execute("UPDATE venues SET name='2005 Workshop' WHERE venue_id=1")
        for period, label, ids in (
            ('', '', [4, 3, 2, 1]),
            (' in 2000', 'in 2000', [1]),
            (' before 2001', 'through 2000', [1]),
            (f' from {self.start} to {self.end}', f'from {self.start} to {self.end}', [4, 3]),
        ):
            with self.subTest(period=period):
                answer = self.ask(f'Newest papers in 2005 Workshop{period}?')
                self.assertEqual(answer['status'], 'answered', answer)
                self.assertIn('2005 Workshop' + (f' {label}' if label else ','), answer['answer'])
                self.assertEqual([r['href'] for r in answer['sources']],
                                 ['/venues/1', *(f'/papers/{n}' for n in ids)])
        empty = self.ask('Latest papers in 2005 Workshop before 2000')
        self.assertEqual(empty['status'], 'insufficient_evidence')
        self.assertIn('through 1999', empty['answer'])

    def test_assistant_has_no_newest_papers_in_empty_venue(self):
        answer = self.ask('Latest papers in Empty Venue')
        self.assertEqual(answer['status'], 'insufficient_evidence', answer)
        self.assertEqual(answer['sources'][0]['href'], '/venues/3')

    def test_assistant_finds_the_newest_paper_in_either_word_order(self):
        with duckdb.connect(str(self.use_fixture_copy())) as db:
            db.execute("INSERT INTO authors VALUES (20, 'Two Papers'), (21, 'Undated Only')")
            db.execute('INSERT INTO publication_authors VALUES (4, 20), (5, 20), (8, 21)')

        for name, status in (('New Researcher', 'answered'), ('Two Papers', 'ambiguous'),
                             ('Undated Only', 'insufficient_evidence'), ('Nobody Known', 'not_found')):
            expected = self.ask(f"What is {name}'s latest paper?")
            self.assertEqual(expected['status'], status, expected)
            for question in (f'What is the most recent paper by {name}?', f'Newest paper by {name}',
                             f"What is {name}'s newest paper?"):
                with self.subTest(question=question):
                    answer = self.ask(question)
                    for field in ('status', 'answer', 'sources', 'calculations'):
                        self.assertEqual(answer[field], expected[field], question)
        self.assertEqual(self.ask('What is the newest paper?')['limitation_code'], 'no_supported_route')

    def test_first_and_oldest_papers(self):
        with duckdb.connect(str(self.use_fixture_copy())) as db:
            db.executemany("INSERT INTO publications VALUES (?, ?, 1, 'article', ?, ?)",
                           [(n, 1980 + n // 2, f'Early Paper {n}', f'conf/test/p{n}') for n in range(20, 32)])
            db.executemany('INSERT INTO publication_authors VALUES (?, 3)', [(n,) for n in (*range(20, 32), 20, 8)])
            db.execute("INSERT INTO authors VALUES (20, 'Undated Only')")
            db.execute('INSERT INTO publication_authors VALUES (8, 20)')

        for wording, ids in (('First paper', [20, 21]), ('Oldest papers', range(20, 30))):
            with self.subTest(wording=wording):
                answer = self.ask(f'{wording} by New Researcher?')
                self.assertEqual(answer['status'], 'answered', answer)
                self.assertIn('without a year', answer['answer'])
                self.assertEqual([s['href'] for s in answer['sources']],
                                 ['/authors/3', *(f'/papers/{n}' for n in ids)])
                for n in ids:
                    self.assertIn(f'Early Paper {n} ({1980 + n // 2})', answer['answer'])
        self.assertEqual(self.ask('First paper by Undated Only')['status'], 'insufficient_evidence')
        self.assertEqual(self.ask('Oldest papers by Unknown Author')['status'], 'not_found')

    def test_assistant_does_not_list_undated_papers_as_the_newest(self):
        with duckdb.connect(str(self.use_fixture_copy())) as db:
            db.execute("INSERT INTO authors VALUES (20, 'Undated Only')")
            db.execute('INSERT INTO publication_authors VALUES (8, 20), (8, 4)')

        some = self.ask('Latest papers by Solo Researcher')
        self.assertEqual([source['href'] for source in some['sources']], ['/authors/4', '/papers/9'])
        self.assertNotIn('Undated Database Systems', some['answer'])
        none = self.ask('Latest papers by Undated Only')
        self.assertEqual(none['status'], 'insufficient_evidence', none)
        self.assertEqual(none['limitation_code'], 'no_dated_author_publications')
        self.assertEqual([source['href'] for source in none['sources']], ['/authors/20'])

    def test_assistant_counts_papers_in_one_year(self):
        answer = self.ask('How many papers did New Researcher publish in 2020?')
        self.assertEqual(answer['status'], 'answered')
        self.assertEqual(answer['calculations'][0]['filters']['year_from_inclusive'], 2020)
        self.assertEqual(answer['calculations'][0]['filters']['year_to_inclusive'], 2020)

    def test_assistant_answers_format_thousands_but_not_years(self):
        inserted = [(100000 + n, 2024, 2, 'article', f'Thousands Separator Fixture {n}',
                     f'conf/test/thousands/{n}') for n in range(1234)]
        with duckdb.connect(str(self.path)) as db:
            db.executemany('INSERT INTO publications VALUES (?, ?, ?, ?, ?, ?)', inserted)
        clear_cache()
        try:
            answer = self.ask('How many papers in New Venue in 2024?')
            self.assertEqual(answer['status'], 'answered', answer)
            self.assertIn('New Venue has 1,234 distinct DBLP publications in 2024.', answer['answer'])
            self.assertNotIn('2,024', answer['answer'])
            trend = self.ask('Show the publication trend for New Venue')
            self.assertEqual(trend['status'], 'answered', trend)
            self.assertIn('2024: 1,234', trend['answer'])
            self.assertNotIn('2,024', trend['answer'])
            ranking = self.ask('Top 10 venues by publications')
            self.assertEqual(ranking['status'], 'answered', ranking)
            self.assertIn('New Venue — 1,238 publications', ranking['answer'])
            self.assertNotIn('2,024', ranking['answer'])
        finally:
            with duckdb.connect(str(self.path)) as db:
                db.execute('DELETE FROM publications WHERE publication_id >= 100000')
            clear_cache()

    def test_graph_links_coauthors_with_each_other(self):
        with duckdb.connect(str(self.path)) as db:
            db.execute('INSERT INTO author_collaboration VALUES (2,3,1)')
            db.execute('INSERT INTO publication_authors VALUES (4,2)')
        clear_cache()
        try:
            link = {'source': '2', 'target': '3', 'weight': 1}
            g = self.get('/api/collaboration?author_id=1')
            self.assertIn(link, g['edges'])
            self.assertEqual(sum(group['size'] for group in g['communities']), len(g['nodes']))
            self.assertIn(link, self.get(f'/api/collaboration?author_id=1&start_year={self.end}&end_year={self.end}')['edges'])
            self.assertNotIn(link, self.get(f'/api/collaboration?author_id=1&end_year={self.start}')['edges'])
        finally:
            with duckdb.connect(str(self.path)) as db:
                db.execute('DELETE FROM author_collaboration WHERE author1_id = 2')
                db.execute('DELETE FROM publication_authors WHERE publication_id = 4 AND author_id = 2')
            clear_cache()

    def test_isolated_researcher(self):
        g = self.get('/api/collaboration?author_id=4')
        self.assertEqual(len(g['nodes']), 1)
        self.assertEqual(g['nodes'][0]['collaborators'], 0)

    def test_decade_aggregation(self):
        rows = self.get('/api/trends/decades')
        self.assertEqual(len(rows), 8)
        d = next(d for d in rows if d['decade']==2000)
        self.assertEqual(d['publications'], 1)
        self.assertEqual(d['authors'], 1)
        self.assertEqual(d['average_authors_per_paper'], 1)
        self.assertEqual(rows[0]['publications'], 0)

    def test_a_partly_recorded_year_is_not_complete(self):
        # One paper is dated end+1, half of the two in the year before, so a later clock changes nothing.
        self.assertEqual(self.get('/api/overview')['last_complete_year'], self.end)
        with patch('backend.app.services.analytics.date') as clock:
            clock.today.return_value = date(self.end + 2, 1, 5)
            self.assertEqual(completed_year(), self.end)

    def test_growth_can_require_earlier_papers(self):
        d = self.get('/api/venues/growth?minimum_recent=1&minimum_historical=1')
        self.assertEqual([r['id'] for r in d['items']], [1])
        self.assertEqual(d['minimum_historical'], 1)

    def test_live_insights(self):
        d = self.get('/api/insights')
        self.assertEqual(d['through_year'], self.end)
        self.assertEqual(len(d['items']), 5)
        self.assertIn('+100.0%', d['items'][0]['observation'])
        self.assertIn('Test Journal', d['items'][2]['observation'])
        self.assertIn('2 collaborators', d['items'][3]['observation'])

    def test_input_validation_and_static_route_order(self):
        for url in ['/api/authors/-1','/api/venues/0','/api/search?q=%20%20','/api/search?q=x','/api/collaboration?limit=501','/api/collaboration?min_weight=0','/api/collaboration?start_year=2025&end_year=2000','/api/authors/rising?sort=DROP%20TABLE','/api/venues/growth?offset=-1','/api/venues/trends?venues='+','.join(str(i) for i in range(13))]:
            with self.subTest(url=url):
                self.assertEqual(self.client.get(url).status_code, 422)
        self.get('/api/authors/rising')
        self.get('/api/venues/growth')
        self.get('/api/authors/top')
        self.get('/api/venues/top')
        self.get('/api/venues/trends')

    def test_missing_entities(self):
        for url in ['/api/authors/999','/api/venues/999','/api/collaboration?author_id=999']:
            self.assertEqual(self.client.get(url).status_code, 404)

    def test_read_only_and_cache(self):
        from backend.app.database import get_connection
        c = get_connection()
        try:
            with self.assertRaises(duckdb.Error):
                c.execute('CREATE TABLE forbidden(id INTEGER)')
        finally:
            c.close()
        with self.assertRaises(ValueError):
            query('DELETE FROM publications')
        with self.assertRaises(ValueError):
            query('DELETE FROM publications', cache=False)
        sql = 'SELECT 1 AS value'
        cached = query(sql)
        self.assertIsNot(query(sql, cache=False), cached)
        self.assertIs(query(sql), cached)
        clear_cache()
        first = self.get('/api/authors/top')
        with patch('backend.app.services.duckdb.get_connection', side_effect=AssertionError('Cache miss')):
            self.assertEqual(self.get('/api/authors/top'), first)

    def test_database_errors_do_not_leak_sql(self):
        clear_cache()
        with patch('backend.app.services.duckdb.get_connection', side_effect=duckdb.IOException('private/path and SELECT secret')):
            with self.assertLogs('backend.app.main', level='ERROR'):
                r = self.client.get('/api/authors/top')
        self.assertEqual(r.status_code, 503)
        self.assertNotIn('secret', r.text)
        self.assertNotIn('private', r.text)

    def test_collaboration_evolution_and_team_distribution(self):
        evo = self.get('/api/trends/collaboration-evolution')
        self.assertIsInstance(evo, list)
        self.assertTrue(len(evo) > 0)
        self.assertIn('average_authors_per_paper', evo[0])
        self.assertIn('unique_authors', evo[0])

        dist = self.get('/api/trends/team-distribution')
        self.assertIsInstance(dist, list)
        self.assertTrue(len(dist) > 0)
        self.assertIn('category', dist[0])
        self.assertIn('percentage', dist[0])

    def test_publication_search_year_bounds(self):
        url = '/api/publications/search'
        response = self.client.get(url, params={'start_year': 2010, 'end_year': 2000})
        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json()['detail'], 'Start year must not exceed end year')

        for params, expected_ids in [
            ({'start_year': self.end, 'end_year': self.end}, {4, 5}),
            ({'start_year': self.end}, {4, 5, 6, 7}),
            ({'end_year': self.start}, {1, 2, 3}),
            ({}, set(range(1, 10))),
        ]:
            with self.subTest(params=params):
                response = self.client.get(url, params=params)
                self.assertEqual(response.status_code, 200)
                self.assertEqual({p['publication_id'] for p in response.json()['items']}, expected_ids)

    def test_publication_search_query_length(self):
        url = '/api/publications/search'
        for q in ('x', ' x '):
            with self.subTest(q=q):
                response = self.client.get(url, params={'q': q})
                self.assertEqual(response.status_code, 422)
                self.assertEqual(response.json()['detail'], 'Enter at least two non-space characters')
        unfiltered = self.get(url)
        self.assertEqual(unfiltered['total'], 9)
        for q in ('', '   '):
            with self.subTest(q=q):
                self.assertEqual(self.client.get(url, params={'q': q}).json(), unfiltered)
        for q in ('Qu', ' Qu ', '"Quantum Algorithms"'):
            with self.subTest(q=q):
                response = self.client.get(url, params={'q': q})
                self.assertEqual(response.status_code, 200)
                self.assertEqual([item['publication_id'] for item in response.json()['items']], [1])

    def test_publications_growth_and_types_timeline(self):
        growth = self.get('/api/publications/growth')
        self.assertIsInstance(growth, list)
        self.assertTrue(len(growth) > 0)
        self.assertIn('year', growth[0])
        self.assertIn('publication_count', growth[0])

        types_tl = self.get('/api/publications/types/timeline')
        self.assertIsInstance(types_tl, list)
        self.assertTrue(len(types_tl) > 0)
        self.assertIn('type', types_tl[0])

    def test_author_advanced_rankings_and_scatter(self):
        collab = self.get('/api/authors/collaborative?limit=5')
        self.assertIsInstance(collab, list)
        self.assertTrue(len(collab) > 0)
        self.assertIn('collaborators', collab[0])

        scatter = self.get('/api/authors/productivity-scatter')
        self.assertIsInstance(scatter, list)
        self.assertTrue(len(scatter) > 0)
        self.assertIn('papers', scatter[0])
        self.assertIn('collaborators', scatter[0])

    def test_network_stats_and_venue_heatmap(self):
        stats = self.get('/api/network/stats')
        self.assertIn('total_researchers', stats)
        self.assertIn('total_collaborations', stats)
        self.assertIn('weight_distribution', stats)
        self.assertTrue(len(stats['weight_distribution']) > 0)

        heatmap = self.get('/api/venues/heatmap?start_year=2000&end_year=2025')
        self.assertIsInstance(heatmap, list)

    def test_insights_card_generation(self):
        ins = self.get('/api/insights')
        self.assertIn('items', ins)
        self.assertTrue(any('Strongest scientific collaboration' in item['title'] for item in ins['items']))

    def test_insight_links(self):
        items = self.get('/api/insights')['items']
        self.assertEqual([item['href'] for item in items], [
            '/', '/', '/venues/1', '/authors/1', '/network?author=1',
        ])

    def test_topics_endpoints(self):
        topics = self.get('/api/topics')
        self.assertIsInstance(topics, list)
        self.assertTrue(len(topics) >= 2)
        self.assertEqual(topics[0]['topic_name'], 'Artificial Intelligence')
        self.assertIn('growth_rate', topics[0])

        timeline = self.get('/api/topics/timeline?topics=1,2&start_year=2020&end_year=2021')
        self.assertIsInstance(timeline, list)
        self.assertTrue(len(timeline) > 0)

        detail = self.get('/api/topics/1')
        self.assertEqual(detail['topic_name'], 'Artificial Intelligence')
        self.assertIn('top_researchers', detail)
        self.assertIn('top_venues', detail)
        self.assertIn('yearly_growth', detail)

    def test_topic_timeline_ignores_nondecimal_digits(self):
        url = '/api/topics/timeline?topics='
        default = self.get(url + 'abc')
        self.assertTrue(default)
        self.assertEqual(self.get(url + '%C2%B2'), default)
        chosen = self.get(url + '1')
        self.assertTrue(chosen)
        self.assertEqual(self.get(url + '1,%C2%B2,abc'), chosen)
        self.assertEqual(self.get(url + '%D9%A1'), chosen)

    def test_publication_and_momentum_offset_bounds(self):
        for route in ('publications/search', 'authors/momentum'):
            url = f'/api/{route}?offset='
            for offset in (-1, 10000001, 99999999999999999999):
                with self.subTest(route=route, offset=offset):
                    self.assertEqual(self.client.get(url + str(offset)).status_code, 422)
            for offset in (0, 1, 10000000):
                with self.subTest(route=route, offset=offset):
                    result = self.get(url + str(offset))
                    self.assertEqual(result['offset'], offset)

    def test_publications_search_and_detail(self):
        search_res = self.get('/api/publications/search?q=Quantum')
        self.assertIn('items', search_res)
        self.assertTrue(len(search_res['items']) > 0)
        self.assertEqual(search_res['items'][0]['publication_id'], 1)
        self.assertIn('authors', search_res['items'][0])

        detail = self.get('/api/publications/1')
        self.assertEqual(detail['publication_id'], 1)
        self.assertIn('authors', detail)

    def test_publication_topics_break_confidence_ties_by_id(self):
        search = self.get('/api/publications/search?q=Cybersecurity')['items'][0]
        detail = self.get('/api/publications/4')
        for paper in (search, detail):
            with self.subTest(paper=paper):
                self.assertEqual([t['topic_id'] for t in paper['topics']], [1, 2])

    def test_momentum_ranking(self):
        momentum = self.get('/api/authors/momentum')
        self.assertIn('items', momentum)
        self.assertTrue(len(momentum['items']) > 0)
        self.assertEqual(momentum['items'][0]['name'], 'New Researcher')
        self.assertIn('explanation', momentum['items'][0])

    INVENTED_FIELDS = {
        'citations', 'influential_citations', 'citation_velocity', 'total_citations', 'h_index',
        'avg_citations_per_paper', 'highly_cited_papers_count', 'impact_profile', 'institution',
        'institution_id', 'top_institutions', 'external_records', 'lineage_summary',
        'external_sources', 'source_conflicts', 'last_updated',
    }

    def _keys(self, value):
        if isinstance(value, dict):
            return set(value).union(*(self._keys(v) for v in value.values()))
        if isinstance(value, list):
            return set().union(*(self._keys(v) for v in value))
        return set()

    def test_responses_have_no_citations_affiliations_or_external_ids(self):
        for url in ('/api/authors/1', '/api/authors/catalog', '/api/authors/1/similar',
                    '/api/publications/1', '/api/publications/search', '/api/topics/1',
                    '/api/search?q=Learning', '/api/data-quality'):
            with self.subTest(url=url):
                self.assertEqual(self._keys(self.get(url)) & self.INVENTED_FIELDS, set())

    def test_endpoints_built_on_invented_data_are_gone(self):
        paths = app.openapi()['paths']
        for prefix in ('/api/institutions', '/api/forecast', '/api/benchmark', '/api/knowledge-graph',
                       '/api/fields', '/api/search/semantic'):
            with self.subTest(prefix=prefix):
                self.assertFalse([path for path in paths if path.startswith(prefix)])
        for url in ('/api/publications/1/lineage', '/api/authors/1/impact'):
            with self.subTest(url=url):
                self.assertEqual(self.client.get(url).status_code, 404)
        for url in ('/api/authors/catalog?sort_by=total_citations', '/api/publications/search?sort_by=citations'):
            with self.subTest(url=url):
                self.assertEqual(self.client.get(url).status_code, 422)

    def test_publications_default_to_newest_first_with_undated_last(self):
        years = [p['year'] for p in self.get('/api/publications/search')['items']]
        self.assertIsNone(years[-1])
        self.assertEqual(years[:-1], sorted(years[:-1], reverse=True))

    def test_publications_filter_by_record_group(self):
        types = ['article', 'inproceedings', 'phdthesis', 'mastersthesis',
                 'incollection', 'book', 'proceedings', None, 'unknown']
        with duckdb.connect(str(self.use_fixture_copy())) as db:
            db.executemany('UPDATE publications SET type = ? WHERE publication_id = ?',
                           [(kind, i) for i, kind in enumerate(types, 1)])

        url = '/api/publications/search?record_group='
        for group, ids in [('journal', [1]), ('conference', [2]), ('thesis', [3, 4]),
                           ('book', [5, 6, 7, 8, 9])]:
            with self.subTest(group=group):
                result = self.get(url + group)
                self.assertEqual(result['total'], len(ids))
                self.assertCountEqual([p['publication_id'] for p in result['items']], ids)

        page = self.get(url + f'book&start_year={self.end}&end_year={self.end + 1}&limit=1&offset=1')
        self.assertEqual(page['total'], 2)
        self.assertEqual([p['publication_id'] for p in page['items']], [5])
        self.assertEqual(self.client.get(url + 'article').status_code, 422)

    def test_data_quality_is_measured_from_the_database(self):
        audits = {a['metric']: a for a in self.get('/api/data-quality')['audits']}
        self.assertEqual(audits['Has a publication year']['completeness_percentage'], 88.89)
        self.assertEqual(audits['Has a publication year']['detail'], '8 of 9')
        self.assertEqual(audits['Linked to at least one author']['completeness_percentage'], 100.0)
        self.assertEqual(audits['Matched to a title-based topic']['detail'], '3 of 9')

    def test_career_needs_dated_papers_and_counts_first_time_coauthors(self):
        self.assertIsNone(self.get('/api/authors/5')['career_intelligence'])
        self.assertEqual(self.client.get('/api/authors/5/career').status_code, 404)
        career = self.get('/api/authors/1/career')
        self.assertEqual((career['first_year'], career['latest_year']), (2000, self.end))
        self.assertIn('Same Name has 4 dated papers', career['narrative'])

    def test_main_topic_counts_papers_and_does_not_guess(self):
        from backend.app.services.career_analytics import NO_TOPIC, _main_topic
        rows = [{'topic_name': 'A', 'count': 1}] * 3 + [{'topic_name': 'B', 'count': 20}]
        self.assertEqual(_main_topic(rows), 'B')
        self.assertEqual(_main_topic([{'topic_name': 'Z', 'count': 1}, {'topic_name': 'C', 'count': 1}]), 'C')
        self.assertEqual(_main_topic([]), NO_TOPIC)

    def test_similarity_uses_real_overlap(self):
        with duckdb.connect(str(self.path)) as db:
            db.execute('INSERT INTO author_topics VALUES (2, 1, 2, 100.0), (4, 1, 1, 100.0)')
        clear_cache()
        try:
            peers = {p['author_id']: p for p in self.get('/api/authors/1/similar')}
        finally:
            with duckdb.connect(str(self.path)) as db:
                db.execute('DELETE FROM author_topics WHERE author_id IN (2, 4)')
            clear_cache()
        # Author 2: same topic, same only venue, direct coauthor, career 2 years against 1 + (end - 2000).
        span = self.end - 2000 + 1
        expected = round(100 * (0.40 + 0.25 + 0.20 + 0.15 * max(0, 1 - (span - 2) / 25)))
        self.assertEqual(peers[2]['similarity_score'], expected)
        # Author 4 shares the topic only, so there is no artificial minimum score.
        self.assertEqual(peers[4]['venue_overlap_pct'], 0.0)
        self.assertLess(peers[4]['similarity_score'], 50)

    def test_betweenness_is_normalized_to_one(self):
        from backend.app.services.graph_analytics import compute_network_intelligence
        nodes = [{'id': i, 'name': i, 'publications': 1, 'collaborators': 1} for i in 'abcd']
        edges = [{'source': 'a', 'target': other, 'weight': 1} for other in 'bcd']
        enriched, _, _ = compute_network_intelligence(nodes, edges, 'a')
        center = next(n for n in enriched if n['id'] == 'a')
        self.assertEqual(center['betweenness_centrality'], 1.0)

    def test_momentum_without_title_classification_is_nullable(self):
        with duckdb.connect(str(self.path)) as db:
            db.execute('UPDATE author_momentum SET primary_topic=NULL WHERE author_id=3')
        clear_cache()
        try:
            rows = self.get('/api/authors/momentum')['items']
            self.assertIsNone(rows[0]['primary_topic'])
        finally:
            with duckdb.connect(str(self.path)) as db:
                db.execute("UPDATE author_momentum SET primary_topic='Computer Vision' WHERE author_id=3")
            clear_cache()

    def test_enhanced_collaboration_network(self):
        graph = self.get('/api/collaboration?author_id=1&limit=10')
        self.assertIn('nodes', graph)
        self.assertIn('edges', graph)
        self.assertIn('communities', graph)
        self.assertIn('bridge_nodes', graph)
        self.assertTrue(len(graph['nodes']) > 0)
        first_node = graph['nodes'][0]
        self.assertIn('community_id', first_node)
        self.assertIn('community_label', first_node)
        names = {n['name'] for n in graph['nodes']}
        for group in graph['communities']:
            self.assertIn(group['label'].split(' and ')[0], names)
        self.assertIn('degree_centrality', first_node)
        self.assertIn('pagerank', first_node)

    def test_bridge_finds_the_shared_coauthor(self):
        data = self.client.get('/api/bridge?source=2&target=3').json()
        self.assertTrue(data['found'])
        self.assertEqual([node['author_id'] for node in data['nodes']], [2, 1, 3])
        self.assertEqual([link['shared_papers'] for link in data['links']], [2, 1])
        self.assertFalse(self.client.get('/api/bridge?source=2&target=4').json()['found'])

    def test_bridge_keeps_a_low_weight_shortcut_beyond_the_first_10000_edges(self):
        with duckdb.connect(str(self.use_fixture_copy())) as db:
            # 2 -> 1 -> 3 is shorter than the heavier 2 -> 4 -> 5 -> 3.
            db.execute('INSERT INTO author_collaboration VALUES (2,4,5), (4,5,5), (3,5,5)')
            db.execute('INSERT INTO author_collaboration SELECT 2, id, 3 FROM range(10, 10010) t(id)')
        data = self.get('/api/bridge?source=2&target=3&max_hops=2')
        self.assertEqual([node['author_id'] for node in data['nodes']], [2, 1, 3])
        self.assertEqual([link['shared_papers'] for link in data['links']], [2, 1])

    def test_bridge_hop_limit_and_equal_length_paths(self):
        with duckdb.connect(str(self.use_fixture_copy())) as db:
            db.execute('INSERT INTO author_collaboration VALUES (1,5,1), (4,5,1), (3,4,1)')
        url = '/api/bridge?source=2&target=4'
        self.assertFalse(self.get(url + '&max_hops=2')['found'])
        for _ in range(2):
            clear_cache()
            data = self.get(url + '&max_hops=3')
            self.assertEqual(data['hops'], 3)
            self.assertEqual([node['author_id'] for node in data['nodes']], [2, 1, 3, 4])
            self.assertEqual([(link['source'], link['target']) for link in data['links']],
                             [(2, 1), (1, 3), (3, 4)])

    def test_bridge_reports_an_incomplete_search_instead_of_no_path(self):
        # Each layer fits separately (one edge, then two), but not together.
        with patch('backend.app.routes.bridge.MAX_BRIDGE_EDGES', 2):
            response = self.client.get('/api/bridge?source=2&target=3')
        self.assertEqual(response.status_code, 422)
        self.assertIn('search limit', response.json()['detail'])
        with patch('backend.app.routes.bridge.MAX_BRIDGE_EDGES', 3):
            self.assertTrue(self.get('/api/bridge?source=2&target=3')['found'])

    # Without this, a key in .env would send the questions to a real model.
    @patch.object(agentic_rag, 'is_agentic_rag_ready', return_value=False)
    def test_assistant_query_endpoint(self, _):
        # Question outside the data
        r = self.client.post('/api/assistant/query', json={'query': 'Compare Stanford vs MIT'})
        self.assertEqual(r.status_code, 200)
        data = r.json()
        self.assertEqual(data['status'], 'outside_scope')
        self.assertEqual(data['sources'], [])
        self.assertNotIn('chart', data)
        self.assertNotIn('research_brief', data)

        # Emerging researchers query
        r2 = self.client.post('/api/assistant/query', json={'query': 'Show me emerging AI researchers'})
        self.assertEqual(r2.status_code, 200)
        self.assertEqual(r2.json()['status'], 'outside_scope')


    def test_publications_search_accepts_extended_year_bounds(self):
        after_2030 = self.get('/api/publications/search?end_year=2050')
        self.assertGreater(after_2030['total'], 0)
        future_start = self.get('/api/publications/search?start_year=2050')
        self.assertEqual(future_start['total'], 0)
        before_1900 = self.get('/api/publications/search?end_year=1850')
        self.assertEqual(before_1900['total'], 0)
        self.assertEqual(self.get('/api/publications/search?start_year=1800&end_year=2100')['total'], after_2030['total'])
        self.assertEqual(self.client.get('/api/publications/search?start_year=1799').status_code, 422)
        self.assertEqual(self.client.get('/api/publications/search?end_year=2101').status_code, 422)

    def test_papers_from_2027_in_career_and_timelines(self):
        with duckdb.connect(str(self.path)) as db:
            db.execute("INSERT INTO publications VALUES (10, 2027, 1, 'article', 'Future Paper in 2027', 'conf/test/p10')")
            db.execute("INSERT INTO publication_authors VALUES (10, 1)")
        clear_cache()
        try:
            profile = self.get('/api/authors/1')
            career = self.get('/api/authors/1/career')
            self.assertEqual(profile['last_publication_year'], 2027)
            self.assertEqual(career['latest_year'], 2027)
            self.assertEqual(profile['career_intelligence']['latest_year'], 2027)
            self.assertIn('to 2027.', career['narrative'])
            self.assertEqual(self.client.get('/api/venues/heatmap?end_year=2027').status_code, 200)
            self.assertEqual(self.client.get('/api/topics/timeline?end_year=2027').status_code, 200)
            self.assertEqual(self.client.get('/api/venues/heatmap?end_year=2101').status_code, 422)
            self.assertEqual(self.client.get('/api/topics/timeline?end_year=2101').status_code, 422)
        finally:
            with duckdb.connect(str(self.path)) as db:
                db.execute("DELETE FROM publication_authors WHERE publication_id = 10")
                db.execute("DELETE FROM publications WHERE publication_id = 10")
            clear_cache()

if __name__ == '__main__':
    main()
