#!/usr/bin/env python3
"""Ensure daily traffic collection using an independent persistent scheduler.

Only reads GitHub APIs and dispatches the existing workflow. Archive writes and
concurrency remain owned by that workflow; this process never clones a repo.
"""

import argparse
import base64
import datetime as dt
import fcntl
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import quote

UTC = dt.timezone.utc


def now():
    return dt.datetime.now(UTC)


def timestamp(value):
    parsed = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise RuntimeError("Timestamp must include timezone")
    return parsed.astimezone(UTC)


def write_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    temp.replace(path)


def load_json(path):
    return json.loads(path.read_text()) if path.exists() else None


def required_cutoff(current):
    # A capture before 00:17 must not suppress the collection due at 00:17.
    cutoff = current.replace(hour=0, minute=17, second=0, microsecond=0)
    return cutoff if current >= cutoff else cutoff - dt.timedelta(days=1)


_EPOCH = "1970-01-01T00:00:00+00:00"

# The one authorized repository (GitHub id 1345516815, owned by jpezzulli) under
# its pre-rename and planned post-rename slugs; archive metadata may carry either.
AUTHORIZED_REPOSITORIES = ("jpezzulli/sglang-rtxpro6000", "jpezzulli/pennyroyal")

# How long GitHub may take to surface a freshly dispatched run on both the
# run-detail and Actions-listing endpoints before we treat it as truly absent.
REGISTRATION_GRACE = dt.timedelta(minutes=15)

# Hard cap on one watchdog invocation's elapsed waiting, shared across any
# in-invocation recovery attempt so a replacement run cannot extend it.
WATCHDOG_WAIT_SECONDS = 300


class MissingRunResource(RuntimeError):
    pass


class GitHub:
    def __init__(self, repository, workflow, deadline=None):
        self.repository = repository
        self.workflow = workflow
        # Optional shared monotonic deadline: CLI calls may then run at most
        # for the remaining budget, so a slow call cannot outlive the wait cap.
        self.deadline = deadline

    def cli_timeout(self):
        if self.deadline is None:
            return 60
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            # Never launch a CLI call at or after the cap: even a minimal
            # timeout could exceed the remainder and outlive the wait budget.
            raise RuntimeError(
                "Traffic watchdog wait budget exhausted; skipping GitHub CLI call"
            )
        return min(60, remaining)

    def command(self, args, result_only=False):
        result = subprocess.run(
            ["/usr/bin/gh", *args],
            capture_output=True,
            text=True,
            timeout=self.cli_timeout(),
            check=False,
        )
        if result_only:
            return result
        if result.returncode:
            # Do not print credential-helper diagnostics or command environment.
            raise RuntimeError(
                f"GitHub CLI failed (exit {result.returncode}) for {args[0]}"
            )
        return result.stdout

    def api(self, path):
        result = self.command(
            [
                "api",
                "--include",
                "-H",
                "X-GitHub-Api-Version: 2022-11-28",
                f"repos/{self.repository}/{path}".rstrip("/"),
            ],
            result_only=True,
        )
        header, separator, body = result.stdout.partition("\n\n")
        status = re.match(r"HTTP/\S+ (\d{3})", header)
        if result.returncode:
            if status and status.group(1) == "404":
                raise MissingRunResource(f"GitHub API resource not found: {path}")
            raise RuntimeError(
                f'GitHub API failed: HTTP {status.group(1) if status else "unknown"}; {path}'
            )
        if not separator or not status or status.group(1) != "200":
            raise RuntimeError(f"Malformed GitHub API response: {path}")
        return json.loads(body)

    def archive(self, branch):
        if self.repository not in AUTHORIZED_REPOSITORIES:
            raise RuntimeError("Watchdog target is not the authorized repository")
        head = self.api("git/ref/heads/" + quote(branch, safe=""))["object"]["sha"]
        # Use Git blobs so a growing lifetime archive does not hit the Contents
        # API's one-megabyte inline-content limit. Pin all reads to one commit.
        tree = self.api("git/trees/" + head)
        if tree.get("truncated"):
            raise RuntimeError("Truncated history tree")
        all_entries = {x["path"] for x in tree["tree"]}
        entries = {x["path"]: x for x in tree["tree"] if x["type"] == "blob"}
        required = ("daily.json", "package-downloads.json")
        if any(path not in entries for path in required):
            raise RuntimeError("Canonical traffic or package archive missing")
        decoded = {}
        for path in required:
            response = self.api("git/blobs/" + entries[path]["sha"])
            if response.get("encoding") != "base64" or not response.get("content"):
                raise RuntimeError(f"Missing or malformed canonical archive: {path}")
            decoded[path] = json.loads(base64.b64decode(response["content"]))
        traffic = decoded["daily.json"]
        package = decoded["package-downloads.json"]
        if (
            traffic.get("repository") not in AUTHORIZED_REPOSITORIES
            or traffic.get("schema_version") != 1
            or not isinstance(traffic.get("days"), dict)
            or not traffic["days"]
        ):
            raise RuntimeError("Canonical traffic archive identity/schema/days invalid")
        if (
            package.get("repository") not in AUTHORIZED_REPOSITORIES
            or package.get("schema_version") != 1
            or not isinstance(package.get("days"), dict)
            or not package["days"]
        ):
            raise RuntimeError("Canonical package archive identity/schema/days invalid")
        traffic_collected = timestamp(traffic["collected_at"])
        package_collected = timestamp(package["collected_at"])
        # HF archive may be genuinely uninitialized (no artifacts at all) during
        # initial rollout; represent that as an old timestamp so the collector
        # dispatches. Established-but-lost HF history fails loudly.
        hf_collected = None
        if "huggingface-downloads.json" in entries:
            response = self.api(
                "git/blobs/" + entries["huggingface-downloads.json"]["sha"]
            )
            if response.get("encoding") != "base64" or not response.get("content"):
                raise RuntimeError(
                    "Missing or malformed canonical archive: huggingface-downloads.json"
                )
            hf = json.loads(base64.b64decode(response["content"]))
            if (
                hf.get("repository") not in AUTHORIZED_REPOSITORIES
                or hf.get("schema_version") != 1
                or not isinstance(hf.get("days"), dict)
                or not hf["days"]
            ):
                raise RuntimeError(
                    "Canonical Hugging Face archive identity/schema/days invalid"
                )
            # A corrupt/timestamp-inconsistent HF document must not be marked
            # current (which would skip recovery): validate ordering and dates.
            try:
                hf_first = timestamp(hf["first_collected_at"])
                hf_collected = timestamp(hf["collected_at"])
                if hf_first > hf_collected:
                    raise RuntimeError(
                        "Canonical Hugging Face archive timestamps out of order"
                    )
                for day, observation in hf["days"].items():
                    if dt.date.fromisoformat(day).isoformat() != day:
                        raise RuntimeError("Invalid Hugging Face archive date")
                    observed_at = timestamp(observation["collected_at"])
                    if (
                        observed_at.date() != dt.date.fromisoformat(day)
                        or not hf_first <= observed_at <= hf_collected
                    ):
                        raise RuntimeError(
                            "Hugging Face observation timestamp is inconsistent with its canonical day"
                        )
            except (KeyError, TypeError, ValueError) as exc:
                raise RuntimeError(
                    f"Canonical Hugging Face archive timestamps invalid: {exc}"
                ) from None
        else:
            has_hf_artifacts = (
                "HUGGINGFACE-DOWNLOADS.md" in all_entries
                or "huggingface-snapshots" in all_entries
            )
            if not has_hf_artifacts and "raw" in all_entries:
                # Check raw subtree for huggingface/ marker
                raw_entries = self.api(
                    "git/trees/"
                    + next(x["sha"] for x in tree["tree"] if x["path"] == "raw")
                )
                has_hf_artifacts = any(
                    e["path"] == "huggingface" for e in raw_entries.get("tree", [])
                )
            if has_hf_artifacts:
                raise RuntimeError(
                    "Established Hugging Face archive missing (canonical JSON lost)"
                )
            hf_collected = dt.datetime.fromisoformat(_EPOCH)
        if max(
            traffic_collected, package_collected, hf_collected
        ) > now() + dt.timedelta(minutes=5):
            raise RuntimeError("Archive collection timestamp is in the future")
        return {
            "head": head,
            "collected_at": traffic_collected.isoformat(),
            "package_collected_at": package_collected.isoformat(),
            "hf_collected_at": hf_collected.isoformat(),
            "through_date": traffic["coverage"]["through_date"],
        }

    def runs(self):
        return self.api(
            "actions/workflows/" + quote(self.workflow, safe="") + "/runs?per_page=30"
        )["workflow_runs"]

    def run(self, run_id):
        return self.api(f"actions/runs/{run_id}")

    def dispatch(self):
        branch = self.api("")["default_branch"]
        output = self.command(
            [
                "workflow",
                "run",
                self.workflow,
                "--repo",
                self.repository,
                "--ref",
                branch,
            ]
        )
        match = re.search(
            re.escape(f"https://github.com/{self.repository}/actions/runs/") + r"(\d+)",
            output,
        )
        return int(match.group(1)) if match else None


def reconcile(
    github,
    state_dir,
    branch,
    wait_seconds=WATCHDOG_WAIT_SECONDS,
    poll_seconds=15,
    retry_retired_pending=False,
    deadline=None,
):
    pending_path = state_dir / "pending.json"
    verified_path = state_dir / "verified.json"
    archive = github.archive(branch)
    pending = load_json(pending_path)
    can_retry_retired_pending = retry_retired_pending and pending is not None
    verified = load_json(verified_path)
    cutoff = required_cutoff(now())
    both_current = (
        timestamp(archive["collected_at"]) >= cutoff
        and timestamp(archive["package_collected_at"]) >= cutoff
        and timestamp(archive["hf_collected_at"]) >= cutoff
    )
    if pending is None and verified is not None and both_current:
        print(
            f'Current: traffic collected {archive["collected_at"]}; package collected '
            f'{archive["package_collected_at"]}; through {archive["through_date"]}',
            flush=True,
        )
        return

    def retry_or_fail(message):
        if can_retry_retired_pending:
            # The daily job has no near-term timer tick. Once an old terminal
            # reference is safely retired, make one fresh collection attempt
            # now, inside the same invocation-wide wait budget.
            return reconcile(
                github, state_dir, branch, poll_seconds=poll_seconds, deadline=deadline
            )
        raise RuntimeError(message)

    # Set when the exact run ID has already been seen in an Actions listing,
    # which counts as an observation for the protection latch below.
    observed_in_listing = False

    if pending is None:
        # Commissioning dispatches once even if a manual capture is already fresh,
        # proving that the timer's noninteractive credentials can execute the path.
        # An existing queued/running collector is adopted to avoid duplicate work.
        active = [r for r in github.runs() if r["status"] != "completed"]
        if active:
            run = max(active, key=lambda r: r["id"])
            pending = {"requested_at": run["created_at"], "run_id": run["id"]}
            observed_in_listing = True
        else:
            pending = {
                "requested_at": now().replace(microsecond=0).isoformat(),
                "run_id": None,
            }
            # Persist intent before dispatch: an interrupted/lost HTTP response
            # must not cause a second collector to be submitted blindly.
            write_json(pending_path, pending)
            pending["run_id"] = github.dispatch()
            print(f'Dispatched traffic collector: run {pending["run_id"]}', flush=True)
        write_json(pending_path, pending)

    if pending["run_id"] is None:
        candidates = [
            r
            for r in github.runs()
            if r["event"] == "workflow_dispatch"
            and timestamp(r["created_at"]) >= timestamp(pending["requested_at"])
        ]
        if not candidates:
            # Wait for GitHub's run listing to settle before allowing a new attempt.
            # Clearing intent after 15 minutes bounds recovery from a failed dispatch.
            if now() - timestamp(pending["requested_at"]) > REGISTRATION_GRACE:
                pending_path.unlink()
                return retry_or_fail("Expired dispatch outcome; retrying collection")
            raise RuntimeError(
                "Dispatch outcome unknown; waiting for run registration before retry"
            )
        pending["run_id"] = max(candidates, key=lambda r: r["id"])["id"]
        observed_in_listing = True
        write_json(pending_path, pending)

    if deadline is None:
        deadline = time.monotonic() + wait_seconds
    # Protection against retiring a propagating run is sticky for this lookup
    # loop: true when the persisted request is recent at entry, and latched
    # once the exact ID is observed in a listing or a detail read succeeds.
    # A later invocation retires it when genuinely old and never observed.
    protected = (
        observed_in_listing
        or now() - timestamp(pending["requested_at"]) <= REGISTRATION_GRACE
    )
    while True:
        try:
            run = github.run(pending["run_id"])
        except MissingRunResource:
            # Only retire a 404 after a successful Actions listing confirms the
            # run is absent. Authentication/transport failures preserve intent.
            listed = github.runs()
            if any(r["id"] == pending["run_id"] for r in listed):
                protected = True
            if protected:
                # Freshly dispatched runs propagate lazily: the listing may
                # already show the run while the detail endpoint still 404s,
                # and a just-dispatched run can briefly be absent from both.
                # Keep polling the same run within the existing wait budget
                # instead of retiring intent and dispatching a duplicate.
                if time.monotonic() >= deadline:
                    raise RuntimeError(
                        f'Traffic run {pending["run_id"]} not visible yet; retained for next timer tick'
                    )
                time.sleep(min(poll_seconds, max(0, deadline - time.monotonic())))
                continue
            pending_path.unlink()
            return retry_or_fail(
                "Pending workflow run no longer exists; retrying collection"
            )
        if run["status"] == "completed":
            if run["conclusion"] != "success":
                pending_path.unlink()
                return retry_or_fail(
                    f'Traffic run {run["id"]} ended {run["conclusion"]}; retrying collection'
                )
            archive = github.archive(branch)
            required = max(timestamp(pending["requested_at"]), required_cutoff(now()))
            if (
                timestamp(archive["collected_at"]) < required
                or timestamp(archive["package_collected_at"]) < required
                or timestamp(archive["hf_collected_at"]) < required
            ):
                pending_path.unlink()
                return retry_or_fail(
                    f'Traffic run {run["id"]} succeeded without fresh traffic, package, and Hugging Face archives; retrying collection'
                )
            write_json(
                verified_path,
                {
                    "verified_at": now().isoformat(),
                    "run_id": run["id"],
                    "run_url": run["html_url"],
                    "archive": archive,
                },
            )
            pending_path.unlink()
            print(
                f'Verified automatic collection: {run["html_url"]}; '
                f'history {archive["head"]}; traffic {archive["collected_at"]}; '
                f'package {archive["package_collected_at"]}; '
                f'hf {archive["hf_collected_at"]}; '
                f'through {archive["through_date"]}',
                flush=True,
            )
            return
        protected = True
        if time.monotonic() >= deadline:
            raise RuntimeError(
                f'Traffic run {run["id"]} still {run["status"]}; retained for next timer tick'
            )
        time.sleep(min(poll_seconds, max(0, deadline - time.monotonic())))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repository", required=True)
    parser.add_argument("--workflow", default="archive-traffic.yml")
    parser.add_argument("--history-branch", default="traffic-history")
    parser.add_argument("--state-dir", type=Path, required=True)
    parser.add_argument("--fail-if-locked", action="store_true")
    parser.add_argument("--retry-retired-pending", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", args.repository):
        raise RuntimeError("Invalid owner/repository")
    args.state_dir.mkdir(parents=True, exist_ok=True)
    with (args.state_dir / "watchdog.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("Another traffic watchdog invocation is active", flush=True)
            if args.fail_if_locked:
                raise RuntimeError("Another traffic watchdog invocation is active")
            return
        deadline = time.monotonic() + WATCHDOG_WAIT_SECONDS
        reconcile(
            GitHub(args.repository, args.workflow, deadline=deadline),
            args.state_dir,
            args.history_branch,
            deadline=deadline,
            retry_retired_pending=args.retry_retired_pending,
        )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(
            f"TRAFFIC ARCHIVE ERROR: {type(exc).__name__}: {exc}",
            file=sys.stderr,
            flush=True,
        )
        sys.exit(1)
