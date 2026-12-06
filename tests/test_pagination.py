import json
import sqlite3
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from service.application import Application
from service.domain import pagination, workflow


def ad(ad_id, agency, doors, rank=None):
    entry = {"id": ad_id, "agency": agency, "doors": doors}
    if rank is not None:
        entry["rank"] = rank
    return entry


class PaginationStore(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.row_factory = sqlite3.Row
        pagination.configure(self.db)

    def catalog(self, ads, session="s1"):
        return pagination.register_catalog(self.db, {"session": session, "ads": ads})

    def page(self, page, size, as_of="2026-12-06T00:00:00Z", session="s1"):
        return pagination.fetch_page(self.db, {"session": session, "page": page,
                                               "size": size, "as_of": as_of})

    def ids(self, result):
        return [entry["id"] for entry in result["ads"]]

    def view(self, door, viewed_at="2026-12-06T00:00:00Z", session="s1"):
        return pagination.record_view(self.db, {"session": session, "door": door,
                                                "viewed_at": viewed_at})


class FeasibilityTest(PaginationStore):
    def test_same_agency_needs_distinct_doors(self):
        # Two ads from one agency, only one shared door: no assignment exists.
        with self.assertRaisesRegex(ValueError, "distinct doors"):
            self.catalog([ad("a1", "agency-x", ["d1"]), ad("a2", "agency-x", ["d1"])])

    def test_agency_recovers_with_a_second_door(self):
        result = self.catalog([ad("a1", "agency-x", ["d1", "d2"]),
                               ad("a2", "agency-x", ["d1"])])
        self.assertEqual(result["ad_count"], 2)

    def test_different_agencies_may_share_a_door(self):
        result = self.catalog([ad("a1", "agency-x", ["d1"]),
                               ad("b1", "agency-y", ["d1"])])
        self.assertEqual(result["agencies"], ["agency-x", "agency-y"])


class FeasibleDoorsTest(unittest.TestCase):
    def test_only_doors_that_keep_the_matching_feasible_count(self):
        ads = [ad("a1", "x", ["d1", "d2"]), ad("a2", "x", ["d1"])]
        possible = pagination.feasible_doors(ads)
        # a2 is forced onto d1, so a1 can only keep d2.
        self.assertEqual(possible, {"a1": {"d2"}, "a2": {"d1"}})

    def test_disjoint_agencies_keep_their_own_doors(self):
        ads = [ad("a1", "x", ["d1"]), ad("b1", "y", ["d9"])]
        self.assertEqual(pagination.feasible_doors(ads),
                         {"a1": {"d1"}, "b1": {"d9"}})

    def test_returns_none_when_unmatchable(self):
        ads = [ad("a1", "x", ["d1"]), ad("a2", "x", ["d1"])]
        self.assertIsNone(pagination.feasible_doors(ads))


class IndependentSetTest(unittest.TestCase):
    def test_maximum_size_then_earliest_rank_sequence(self):
        # Path 1-2-3-4: maximum independent sets have two nodes;
        # the lexicographically earliest pair on the rank order is [1, 3].
        conflict = {1: {2}, 2: {1, 3}, 3: {2, 4}, 4: {3}}
        chosen = pagination._best_independent_set([1, 2, 3, 4], conflict)
        self.assertEqual(chosen, [1, 3])

    def test_star_prefers_leaf_set_over_single_center(self):
        conflict = {0: {1, 2, 3}, 1: {0}, 2: {0}, 3: {0}}
        chosen = pagination._best_independent_set([0, 1, 2, 3], conflict)
        self.assertEqual(sorted(chosen), [1, 2, 3])

    def test_no_conflicts_keeps_rank_order(self):
        conflict = {i: set() for i in range(5)}
        self.assertEqual(pagination._best_independent_set([0, 1, 2, 3, 4], conflict),
                         [0, 1, 2, 3, 4])


class PageDedupTest(PaginationStore):
    def setUp(self):
        super().setUp()
        # x1/y1 and x2/y2 are the same two houses (shared doors d1, d2);
        # x3 and y3 are distinct houses advertised by one agency each.
        self.catalog([
            ad("x1", "x", ["d1"], rank=1),
            ad("x2", "x", ["d2"], rank=2),
            ad("x3", "x", ["d4"], rank=3),
            ad("y1", "y", ["d1"], rank=4),
            ad("y2", "y", ["d2"], rank=5),
            ad("y3", "y", ["d3"], rank=6),
        ])

    def test_page_never_repeats_a_house_and_fills_with_rank_order(self):
        first = self.page(1, 3)
        # x1 and y1 share d1, x2 and y2 share d2; the MIS keeps the earlier
        # x-agency ads and fills the rest with the unique houses.
        self.assertEqual(self.ids(first), ["x1", "x2", "x3"])
        self.assertFalse(first["exhausted"])

    def test_pages_continue_without_repeating_sent_houses(self):
        self.page(1, 3)
        second = self.page(2, 3)
        # The x agency already showed houses d1/d2/d4, so y can only add d3.
        self.assertEqual(self.ids(second), ["y3"])
        self.assertTrue(second["exhausted"])

    def test_third_page_is_empty_and_marks_exhaustion(self):
        self.page(1, 3)
        self.page(2, 3)
        third = self.page(3, 3)
        self.assertEqual(third["ads"], [])
        self.assertTrue(third["exhausted"])

    def test_small_request_size_does_not_pack_conflicting_houses(self):
        first = self.page(1, 2)
        self.assertEqual(self.ids(first), ["x1", "x2"])
        second = self.page(2, 2)
        self.assertEqual(self.ids(second), ["x3", "y3"])

    def test_rereading_a_frozen_page_returns_the_original_ads(self):
        first = self.page(1, 2)
        again = self.page(1, 2, as_of="2026-12-07T00:00:00Z")
        self.assertTrue(again["frozen"])
        self.assertEqual(again["ads"], first["ads"])

    def test_frozen_page_rejects_a_changed_size(self):
        self.page(1, 2)
        with self.assertRaisesRegex(ValueError, "keeps the size"):
            self.page(1, 3)

    def test_every_issued_page_uses_distinct_doors_within_and_across_pages(self):
        seen_doors = []
        for page_no in (1, 2, 3):
            result = self.page(page_no, 2)
            doors = [entry["door"] for entry in result["ads"]]
            self.assertEqual(len(doors), len(set(doors)))
            seen_doors.extend(doors)
        self.assertEqual(len(seen_doors), len(set(seen_doors)))


class BrowsingTest(PaginationStore):
    def setUp(self):
        super().setUp()
        self.catalog([
            ad("x1", "x", ["d1"], rank=1),
            ad("x2", "x", ["d2"], rank=2),
            ad("y1", "y", ["d1"], rank=3),
            ad("y2", "y", ["d2"], rank=4),
            ad("y3", "y", ["d3"], rank=5),
        ])

    def test_viewed_house_is_skipped_for_every_agency(self):
        self.view("d1")
        first = self.page(1, 4)
        # Both x1 and y1 resolve to house d1, so both disappear; d3 remains.
        self.assertEqual(self.ids(first), ["x2", "y3"])

    def test_late_view_only_counts_from_the_next_page(self):
        first = self.page(1, 2, as_of="2026-12-06T08:00:00Z")
        self.assertEqual(self.ids(first), ["x1", "x2"])
        # The view happens after page one was built, even if recorded promptly.
        self.view("d3", viewed_at="2026-12-06T09:00:00Z")
        second = self.page(2, 2, as_of="2026-12-06T10:00:00Z")
        self.assertNotIn("y3", self.ids(second))
        # Re-reading the frozen first page still shows the original ads.
        self.assertEqual(self.ids(self.page(1, 2, as_of="2026-12-06T10:00:00Z")),
                         self.ids(first))

    def test_view_arriving_after_a_page_was_built_does_not_rewrite_it(self):
        first = self.page(1, 4, as_of="2026-12-06T08:00:00Z")
        self.view("d2", viewed_at="2026-12-06T07:00:00Z")
        reread = self.page(1, 4, as_of="2026-12-06T12:00:00Z")
        self.assertEqual(self.ids(reread), self.ids(first))

    def test_future_view_is_not_visible_yet(self):
        self.view("d1", viewed_at="2026-12-07T00:00:00Z")
        first = self.page(1, 4, as_of="2026-12-06T00:00:00Z")
        self.assertIn("x1", self.ids(first))


class SessionIsolationTest(PaginationStore):
    def test_pages_and_views_do_not_leak_between_sessions(self):
        self.catalog([ad("a1", "x", ["d1"])], session="left")
        self.catalog([ad("b1", "y", ["d1"]), ad("b2", "y", ["d2"])], session="right")
        self.view("d1", session="right")
        left = self.page(1, 2, session="left")
        right = self.page(1, 2, session="right")
        self.assertEqual(self.ids(left), ["a1"])
        self.assertEqual(self.ids(right), ["b2"])

    def test_pages_must_be_requested_in_order(self):
        self.catalog([ad("a1", "x", ["d1"]), ad("a2", "x", ["d2"])])
        with self.assertRaisesRegex(ValueError, "request page 1"):
            self.page(3, 1)


class AmbiguousDoorTest(PaginationStore):
    def test_ad_kept_only_while_it_still_has_an_unblocked_possible_door(self):
        # a2 must take d1, leaving a1 on d2; viewing d2 removes a1 entirely.
        self.catalog([ad("a1", "x", ["d1", "d2"], rank=1),
                      ad("a2", "x", ["d1"], rank=2)])
        self.view("d2")
        first = self.page(1, 4)
        self.assertEqual(self.ids(first), ["a2"])


class CatalogGuardTest(PaginationStore):
    def test_catalog_replacement_allowed_before_pages_but_not_after(self):
        self.catalog([ad("a1", "x", ["d1"])])
        self.catalog([ad("a1", "x", ["d1"]), ad("a2", "x", ["d2"])])
        self.page(1, 1)
        with self.assertRaisesRegex(ValueError, "after pages"):
            self.catalog([ad("a1", "x", ["d1"])])

    def test_fetch_without_catalog_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "no catalog"):
            pagination.fetch_page(self.db, {"session": "missing", "page": 1, "size": 2,
                                            "as_of": "2026-12-06T00:00:00Z"})

    def test_validation_rules(self):
        with self.assertRaisesRegex(ValueError, "nonempty"):
            pagination.register_catalog(self.db, {"session": "s1", "ads": []})
        with self.assertRaisesRegex(ValueError, "candidate door"):
            self.catalog([ad("a1", "x", [])])
        with self.assertRaisesRegex(ValueError, "duplicate ad id"):
            self.catalog([ad("a1", "x", ["d1"]), ad("a1", "y", ["d2"])])
        with self.assertRaisesRegex(ValueError, "UTC timestamp"):
            pagination.fetch_page(self.db, {"session": "s1", "page": 1, "size": 2,
                                            "as_of": "not-a-stamp"})


class WorkflowWiringTest(unittest.TestCase):
    def test_actions_and_replay_set_registered(self):
        for name in ("register-catalog", "record-house-view", "fetch-rental-page"):
            self.assertIn(name, workflow.ACTIONS)
        self.assertIn("fetch-rental-page", workflow.REPLAY_ACTIONS)

    def test_configure_is_idempotent(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        workflow.configure(db)
        workflow.configure(db)


class ApplicationConcurrencyTest(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "pages.sqlite"
        self.app = Application(self.path, workflow.configure, workflow.ACTIONS,
                               workflow.REPLAY_ACTIONS)
        ads = [ad(f"x{i}", "x", [f"d{i}"], rank=i) for i in range(1, 7)]
        ads += [ad(f"y{i}", "y", [f"e{i}"], rank=10 + i) for i in range(1, 7)]
        self.app.dispatch("register-catalog", {"session": "s1", "ads": ads})

    def fetch(self, page_no, request_id=None):
        return self.app.dispatch(
            "fetch-rental-page",
            {"session": "s1", "page": page_no, "size": 3,
             "as_of": "2026-12-06T00:00:00Z"},
            request_id,
        )

    def test_parallel_retries_of_one_page_build_it_once(self):
        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(lambda _: self.fetch(1, "page-1-key"), range(12)))
        # Exactly one request built the page; the rest replayed the frozen copy.
        self.assertEqual(sum(not replayed for _, replayed in results), 1)
        payloads = {tuple(ad["id"] for ad in result["ads"]) for result, _ in results}
        self.assertEqual(len(payloads), 1)
        with self.app.storage.connection() as db:
            stored = db.execute("SELECT COUNT(*) FROM rental_pages").fetchone()[0]
        self.assertEqual(stored, 1)

    def test_concurrent_callers_for_the_next_page_stay_disjoint_across_pages(self):
        # Each round, several callers race for the single next page; the losers
        # replay the frozen copy. Rounds then advance to the following page.
        for page_no in range(1, 5):
            with ThreadPoolExecutor(max_workers=4) as pool:
                round_results = list(pool.map(lambda _: self.fetch(page_no), range(4)))
            # Every caller in a round saw the exact same frozen page.
            payloads = {tuple(ad["id"] for ad in result["ads"])
                        for result, _ in round_results}
            self.assertEqual(len(payloads), 1)
        with self.app.storage.connection() as db:
            rows = [row["ads"] for row in db.execute(
                "SELECT ads FROM rental_pages ORDER BY page_no")]
        all_doors = [ad["door"] for payload in rows for ad in json.loads(payload)]
        all_ids = [ad["id"] for payload in rows for ad in json.loads(payload)]
        self.assertEqual(len(all_doors), len(set(all_doors)))
        self.assertEqual(len(all_ids), len(set(all_ids)))
        self.assertEqual(len(rows), 4)

    def test_pages_must_open_in_order(self):
        from service.errors import ServiceError
        with self.assertRaises(ServiceError) as caught:
            self.fetch(2)
        self.assertEqual(caught.exception.status, 422)

    def test_retry_without_idempotency_key_never_adds_a_page(self):
        first, _ = self.fetch(1)
        again, _ = self.fetch(1)
        self.assertEqual(again["ads"], first["ads"])
        self.assertTrue(again["frozen"])
        with self.app.storage.connection() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM rental_pages").fetchone()[0], 1)
