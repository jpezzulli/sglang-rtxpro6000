"""Focused archive integrity checks; no network calls or repository checkout."""

import copy
import importlib.util
import json
import os
import unittest
from pathlib import Path
from unittest.mock import patch

spec = importlib.util.spec_from_file_location(
    "archive", Path(__file__).with_name("archive_traffic.py")
)
a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a)


def sample(start="2026-08-24", end="2026-08-26", count=10):
    raw = {"referrers": [], "paths": []}
    for kind in ("views", "clones"):
        rows = [
            {"timestamp": d + "T00:00:00Z", "count": count, "uniques": min(count, 3)}
            for d in a.dates(start, end)
        ]
        raw[kind] = {
            "count": sum(r["count"] for r in rows),
            "uniques": min(count, 3),
            kind: rows,
        }
    return raw


class ArchiveTests(unittest.TestCase):
    def test_repository_metrics_request_uses_repository_root_without_trailing_slash(
        self,
    ):
        seen = []

        class Response:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return b'{"id":1345516815,"owner":{"login":"jpezzulli"},"stargazers_count":12,"forks_count":3}'

        original = a.urllib.request.urlopen
        a.urllib.request.urlopen = (
            lambda request, timeout: seen.append(request.full_url) or Response()
        )
        try:
            self.assertEqual(
                a.collect_repository_metrics(a.API("test")), {"stars": 12, "forks": 3}
            )
        finally:
            a.urllib.request.urlopen = original
        self.assertEqual(seen, [f"https://api.github.com/repos/{a.REPOSITORY}"])

    def test_overlap_corrections_preserve_older_days_and_uniques(self):
        old = a.merge(None, sample(), "2026-08-27T01:00:00Z")
        untouched = copy.deepcopy(old)
        new = a.merge(
            old, sample("2026-08-25", "2026-08-27", 2), "2026-08-28T01:00:00Z"
        )
        self.assertEqual(new["days"]["2026-08-24"]["views"]["count"], 10)
        self.assertEqual(new["days"]["2026-08-25"]["views"], {"count": 2, "uniques": 2})
        self.assertEqual(len(new["days"]), 4)
        self.assertEqual(old, untouched)

    def test_missing_launch_dates_are_not_invented(self):
        raw = sample("2026-08-26", "2026-08-28")
        h = a.merge(None, raw, "2026-08-29T00:17:00Z")
        self.assertEqual(
            h["coverage"]["missing_dates_through_latest_exposed"],
            ["2026-08-24", "2026-08-25"],
        )
        self.assertEqual(h["coverage"]["not_yet_exposed_dates"], ["2026-08-29"])
        self.assertNotIn(
            "Exact cumulative",
            a.render(h, raw, "snapshot.json", {"stars": 12, "forks": 3}),
        )

    def test_bad_responses_fail_without_mutating_history(self):
        old = a.merge(None, sample(), "2026-08-27T01:00:00Z")
        original = copy.deepcopy(old)
        cases = []
        r = sample()
        r["views"]["views"] = []
        cases.append(r)
        r = sample()
        r["views"]["count"] = 999
        cases.append(r)
        cases.append(sample(count=0))
        r = sample()
        r["views"]["views"][0]["count"] = -1
        cases.append(r)
        r = sample()
        r["views"]["views"][0]["uniques"] = True
        cases.append(r)
        r = sample()
        r["views"]["views"][1]["timestamp"] = r["views"]["views"][0]["timestamp"]
        cases.append(r)
        r = sample()
        r["paths"] = [{"path": "/x", "count": 1, "uniques": 1}]
        cases.append(r)
        for raw in cases:
            with self.subTest(raw=raw), self.assertRaises(a.ArchiveError):
                a.merge(old, raw, "2026-08-28T01:00:00Z")
            self.assertEqual(old, original)

    def test_stale_collection_fails(self):
        old = a.merge(None, sample(), "2026-08-27T01:00:00Z")
        with self.assertRaises(a.ArchiveError):
            a.merge(old, sample(), "2026-08-26T01:00:00Z")

    def test_daily_zero_is_retained_and_uniques_label_is_honest(self):
        raw = sample(count=0)
        h = a.merge(None, raw, "2026-08-27T01:00:00Z")
        summary = a.render(h, raw, "snapshot.json", {"stars": 12, "forks": 3})
        self.assertEqual(h["days"]["2026-08-24"]["views"]["count"], 0)
        self.assertIn("sum_of_daily_uniques", summary)
        self.assertNotIn("lifetime_unique_users", summary)
        self.assertIn("Exact cumulative views", summary)

    def test_repository_metrics_preserve_prior_days_and_update_same_day(self):
        first = a.merge_repository_metrics(
            None, {"stars": 12, "forks": 3}, "2026-09-19T01:00:00Z"
        )
        updated = a.merge_repository_metrics(
            first, {"stars": 13, "forks": 4}, "2026-09-19T12:00:00Z"
        )
        next_day = a.merge_repository_metrics(
            updated, {"stars": 14, "forks": 4}, "2026-09-20T01:00:00Z"
        )
        self.assertEqual(
            next_day["days"]["2026-09-19"],
            {"stars": 13, "forks": 4, "collected_at": "2026-09-19T12:00:00Z"},
        )
        self.assertEqual(next_day["days"]["2026-09-20"]["stars"], 14)
        with self.assertRaises(a.ArchiveError):
            a.merge_repository_metrics(
                next_day, {"stars": -1, "forks": 4}, "2026-09-21T01:00:00Z"
            )
        corrupt = copy.deepcopy(next_day)
        corrupt["days"]["2026-09-20"]["collected_at"] = "2026-09-20T99:99:99Z"
        with self.assertRaises(a.ArchiveError):
            a.validate_repository_metrics_history(corrupt)
        with self.assertRaises(a.ArchiveError):
            a.merge_repository_metrics(
                None, {"stars": 12, "forks": 3}, "2026-09-18T01:00:00Z"
            )

    def test_branch_race_fails_before_ref_update(self):
        class Fake:
            calls = []

            def request(self, path, method="GET", data=None):
                self.calls.append((path, method, data))
                if path == "git/trees":
                    return {"sha": "tree"}
                if path == "git/commits":
                    return {"sha": "newcommit"}
                return {"object": {"sha": "otherwriter"}}

        api = Fake()
        with self.assertRaises(a.ArchiveError):
            a.publish(api, "original", "basetree", {"daily.json": "{}"}, "test")
        self.assertFalse(any(call[1] == "PATCH" for call in api.calls))

    def test_snapshot_paths_and_raw_bytes_survive_updates(self):
        raw = sample()
        bodies = {k: json.dumps(v).encode() for k, v in raw.items()}
        captured = []
        original_read, original_publish = a.read_history, a.publish
        a.read_history = lambda *args, **kwargs: (None, None, None)
        a.publish = (
            lambda api, head, tree, files, message: captured.append(files) or "sha"
        )
        try:
            a.archive(None, raw, bodies, "2026-08-27T00:17:00Z", "test", seed=True)
            for key, value in bodies.items():
                self.assertEqual(
                    captured[0][f"raw/first-run/{key}.json"].encode(), value
                )
            self.assertEqual(
                len([p for p in captured[0] if p.startswith("snapshots/")]), 1
            )
            self.assertNotIn("repository-metrics.json", captured[0])
        finally:
            a.read_history, a.publish = original_read, original_publish

    def test_regular_archive_persists_current_repository_metrics(self):
        raw = sample()
        bodies = {k: json.dumps(v).encode() for k, v in raw.items()}
        old = a.merge(None, raw, "2026-08-27T00:17:00Z")
        captured = []
        original_read, original_metrics_read, original_publish = (
            a.read_history,
            a.read_repository_metrics_history,
            a.publish,
        )
        a.read_history = lambda *args, **kwargs: ("head", "tree", old)
        a.read_repository_metrics_history = lambda *args, **kwargs: None
        a.publish = (
            lambda api, head, tree, files, message: captured.append(files) or "sha"
        )
        try:
            a.archive(
                None,
                raw,
                bodies,
                "2026-09-19T00:17:00Z",
                "test",
                {"stars": 12, "forks": 3},
            )
            metric_history = json.loads(captured[0]["repository-metrics.json"])
            self.assertEqual(metric_history["days"]["2026-09-19"]["forks"], 3)
            snapshot = next(
                v for p, v in captured[0].items() if p.startswith("snapshots/")
            )
            self.assertEqual(json.loads(snapshot)["repository_metrics"]["stars"], 12)
        finally:
            a.read_history, a.read_repository_metrics_history, a.publish = (
                original_read,
                original_metrics_read,
                original_publish,
            )

    def test_metrics_request_rejects_unauthorized_repository_identity(self):
        class Response:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return b'{"id":42,"owner":{"login":"mallory"},"stargazers_count":12,"forks_count":3}'

        original = a.urllib.request.urlopen
        a.urllib.request.urlopen = lambda request, timeout: Response()
        try:
            with self.assertRaises(a.ArchiveError):
                a.collect_repository_metrics(a.API("test"))
        finally:
            a.urllib.request.urlopen = original

    def test_resolve_repository_accepts_both_slugs_and_rejects_unrelated(self):
        original = a.REPOSITORY
        try:
            for slug in ("jpezzulli/sglang-rtxpro6000", "jpezzulli/pennyroyal"):
                with patch.dict(os.environ, {"GITHUB_REPOSITORY": slug}):
                    self.assertEqual(a.resolve_repository(), slug)
            for slug in ("mallory/pennyroyal", "jpezzulli/unrelated", ""):
                with patch.dict(
                    os.environ, {"GITHUB_REPOSITORY": slug}
                ), self.assertRaises(a.ArchiveError):
                    a.resolve_repository()
        finally:
            a.REPOSITORY = original

    def test_pre_rename_history_appends_under_new_slug_and_unrelated_is_rejected(self):
        legacy = a.merge(
            None, sample(), "2026-08-27T01:00:00Z"
        )  # written before the rename
        self.assertEqual(legacy["repository"], "jpezzulli/sglang-rtxpro6000")
        legacy_metrics = a.merge_repository_metrics(
            None, {"stars": 1, "forks": 1}, "2026-09-19T01:00:00Z"
        )
        original = a.REPOSITORY
        a.REPOSITORY = "jpezzulli/pennyroyal"
        try:
            a.validate_history(legacy)  # immutable old metadata stays readable
            merged = a.merge(
                legacy, sample("2026-08-26", "2026-08-28", 2), "2026-08-28T01:00:00Z"
            )
            self.assertEqual(merged["repository"], "jpezzulli/pennyroyal")
            self.assertEqual(merged["days"]["2026-08-24"], legacy["days"]["2026-08-24"])
            a.validate_repository_metrics_history(legacy_metrics)  # old slug readable
            metrics = a.merge_repository_metrics(
                legacy_metrics, {"stars": 2, "forks": 1}, "2026-09-20T01:00:00Z"
            )
            self.assertEqual(
                metrics["repository"], "jpezzulli/pennyroyal"
            )  # appended under new slug
            self.assertEqual(metrics["days"]["2026-09-19"]["stars"], 1)
            for bad in ("mallory/sglang-rtxpro6000", "jpezzulli/unrelated", None):
                unrelated = copy.deepcopy(legacy)
                unrelated["repository"] = bad
                with self.subTest(repository=bad), self.assertRaises(a.ArchiveError):
                    a.validate_history(unrelated)
                unrelated = copy.deepcopy(legacy_metrics)
                unrelated["repository"] = bad
                with self.subTest(repository=bad), self.assertRaises(a.ArchiveError):
                    a.validate_repository_metrics_history(unrelated)
        finally:
            a.REPOSITORY = original


if __name__ == "__main__":
    unittest.main()
