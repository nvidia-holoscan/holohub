# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the workflow's authorization and issue snapshots without GitHub writes."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import yaml


ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(shutil.which("jq"), "jq is required by the workflow")
class RegistryWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.workflow = yaml.safe_load((ROOT / ".github/workflows/registry-request.yml").read_text())
        self.jobs = self.workflow["jobs"]
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.responses = {
            "repos/example/registry/collaborators/reviewer/permission": "write",
            "repos/example/registry/issues/42": {
                "number": 42, "state": "open", "body": "approved", "updated_at": "2026-12-01T10:00:00Z",
            },
            "repos/example/registry/actions/runs/123": "2026-12-01T10:01:00Z",
        }
        self.env = {
            **os.environ, "PATH": f"{self.root}:{os.environ['PATH']}", "FIXTURE_ROOT": str(self.root),
            "GITHUB_REPOSITORY": "example/registry", "GITHUB_ACTOR": "reviewer", "ISSUE_NUMBER": "42",
            "APPROVED_BODY_SHA256": hashlib.sha256(b"approved").hexdigest(),
            "GITHUB_SHA": "base-sha", "GITHUB_RUN_ID": "123", "RUNNER_TEMP": str(self.root), "EVENT_NAME": "issues",
            "GITHUB_OUTPUT": str(self.root / "output"), "GITHUB_EVENT_PATH": str(self.root / "event.json"),
        }
        (self.root / "event.json").write_text(json.dumps({"issue": self.responses["repos/example/registry/issues/42"]}))
        fake = self.root / "gh"
        fake.write_text(f"#!{sys.executable}\n" + '''import json, os, pathlib, subprocess, sys
root = pathlib.Path(os.environ["FIXTURE_ROOT"])
with (root / "calls").open("a") as stream:
    print(json.dumps(sys.argv[1:]), file=stream)
responses = json.loads((root / "responses.json").read_text())
args = sys.argv[1:]
key = (args[3] if args[1] == "--method" else args[1]) if args[0] == "api" else " ".join(args[:2])
response = responses[" ".join(args) if " ".join(args) in responses else key]
if isinstance(response, dict) and "exit" in response:
    sys.exit(response["exit"])
if args[:2] in (["pr", "list"], ["run", "list"]) and "--jq" in args:
    subprocess.run(["jq", "-r", args[args.index("--jq") + 1]], input=json.dumps(response), text=True, check=True)
else:
    print(json.dumps(response) if isinstance(response, (dict, list)) else response)
''')
        fake.chmod(0o755)

    def run_step(self, job, name=None):
        (self.root / "responses.json").write_text(json.dumps(self.responses))
        steps = self.jobs[job]["steps"]
        step = steps[0] if name is None else next(step for step in steps if step["name"] == name)
        # Match GitHub's default shell unless the workflow explicitly selects bash.
        shell = ["bash", "-e"]
        if self.workflow.get("defaults", {}).get("run", {}).get("shell") == "bash":
            shell = ["bash", "--noprofile", "--norc", "-e", "-o", "pipefail"]
        return subprocess.run([*shell, "-c", step["run"]],
                              env=self.env, capture_output=True, text=True, timeout=10)

    def calls(self):
        return [json.loads(line) for line in (self.root / "calls").read_text().splitlines()]

    def test_only_writers_can_authorize_issue_events_and_dispatches(self):
        for event in ("issues", "workflow_dispatch"):
            for permission in ("admin", "write", "read", "triage", "none"):
                with self.subTest(event=event, permission=permission):
                    self.env["EVENT_NAME"] = event
                    self.responses["repos/example/registry/collaborators/reviewer/permission"] = permission
                    (self.root / "output").write_text("")
                    result = self.run_step("authorize")
                    self.assertEqual(0, result.returncode, result.stderr)
                    expected = "true" if permission in ("admin", "write") else "false"
                    self.assertEqual(f"allowed={expected}\n", (self.root / "output").read_text())

    def test_permission_lookup_failure_never_authorizes(self):
        self.responses["repos/example/registry/collaborators/reviewer/permission"] = {"exit": 1}
        result = self.run_step("authorize")
        self.assertNotEqual(0, result.returncode)
        self.assertFalse((self.root / "output").exists())

    def test_writer_job_depends_on_read_only_authorization(self):
        self.assertEqual({"contents": "read"}, self.jobs["authorize"]["permissions"])
        self.assertEqual("authorize", self.jobs["request"]["needs"])
        self.assertEqual("needs.authorize.outputs.allowed == 'true'", self.jobs["request"]["if"])
        self.assertEqual("${{ steps.permission.outputs.allowed }}", self.jobs["authorize"]["outputs"]["allowed"])
        triggers = self.workflow.get("on", self.workflow.get(True))
        self.assertTrue(triggers["workflow_dispatch"]["inputs"]["body_sha256"]["required"])
        snapshot = next(step for step in self.jobs["request"]["steps"] if step["name"] == "Read the approved issue snapshot")
        self.assertEqual("${{ inputs.body_sha256 }}", snapshot["env"]["APPROVED_BODY_SHA256"])
        self.assertNotIn("contents", self.jobs["withdraw"]["permissions"])
        self.assertIn("github.event.action == 'closed'", self.jobs["withdraw"]["if"])

    def test_older_approved_event_cannot_replace_a_newer_proposal(self):
        self.responses["repos/example/registry/issues/42"]["body"] = "newer approved revision"
        result = self.run_step("request", "Read the approved issue snapshot")
        self.assertNotEqual(0, result.returncode)
        self.assertFalse((self.root / "issue.json").exists())

    def test_matching_event_is_not_rejected_for_metadata_only_changes(self):
        self.responses["repos/example/registry/issues/42"]["updated_at"] = "2026-12-01T10:02:00Z"
        result = self.run_step("request", "Read the approved issue snapshot")
        self.assertEqual(0, result.returncode, result.stderr)
        self.assertEqual("approved", json.loads((self.root / "issue.json").read_text())["body"])

    def test_dispatch_rejects_body_edits_before_or_after_dispatch(self):
        self.env["EVENT_NAME"] = "workflow_dispatch"
        for updated in ("2026-12-01T10:00:30Z", "2026-12-01T10:01:00Z", "2026-12-01T10:02:00Z"):
            with self.subTest(updated=updated):
                self.responses["repos/example/registry/issues/42"].update(body="unreviewed", updated_at=updated)
                result = self.run_step("request", "Read the approved issue snapshot")
                self.assertNotEqual(0, result.returncode)
                self.assertFalse((self.root / "issue.json").exists())

    def test_dispatch_hash_preserves_unicode_and_trailing_newlines(self):
        self.env["EVENT_NAME"] = "workflow_dispatch"
        body = "Review 🗂️\n\n"
        self.env["APPROVED_BODY_SHA256"] = hashlib.sha256(body.encode()).hexdigest()
        self.responses["repos/example/registry/issues/42"].update(body=body, updated_at="2026-12-01T10:02:00Z")
        result = self.run_step("request", "Read the approved issue snapshot")
        self.assertEqual(0, result.returncode, result.stderr)
        self.assertEqual(body, json.loads((self.root / "issue.json").read_text())["body"])

    def test_dispatch_accepts_an_unchanged_reviewed_issue(self):
        self.env["EVENT_NAME"] = "workflow_dispatch"
        result = self.run_step("request", "Read the approved issue snapshot")
        self.assertEqual(0, result.returncode, result.stderr)
        self.assertEqual(self.responses["repos/example/registry/issues/42"],
                         json.loads((self.root / "issue.json").read_text()))

    def test_current_closed_state_overrides_an_older_open_event(self):
        self.responses["repos/example/registry/issues/42"]["state"] = "closed"
        result = self.run_step("request", "Read the approved issue snapshot")
        self.assertEqual(0, result.returncode, result.stderr)
        self.assertEqual("closed", json.loads((self.root / "issue.json").read_text())["state"])

    def test_delayed_edit_of_a_closed_issue_preserves_its_reopened_state(self):
        issue = {**self.responses["repos/example/registry/issues/42"], "state": "closed"}
        (self.root / "event.json").write_text(json.dumps({"issue": issue}))
        result = self.run_step("request", "Read the approved issue snapshot")
        self.assertEqual(0, result.returncode, result.stderr)
        self.assertEqual("open", json.loads((self.root / "issue.json").read_text())["state"])

    def test_withdrawal_closes_only_matching_bot_proposals_without_processing_sources(self):
        self.responses["repos/example/registry/issues/42"] = "closed"
        self.responses.update({"pr list": [
            {"number": 7, "headRefName": "automation/registry-issue-42", "isCrossRepository": False},
            {"number": 8, "headRefName": "automation/registry-issue-420", "isCrossRepository": False},
            {"number": 9, "headRefName": "automation/registry-issue-42", "isCrossRepository": True},
        ], "pr close": ""})
        result = self.run_step("withdraw")
        self.assertEqual(0, result.returncode, result.stderr)
        closes = [call for call in self.calls() if call[:2] == ["pr", "close"]]
        self.assertEqual([["pr", "close", "7", "--repo", "example/registry"]], closes)

    def test_failed_proposal_lookup_fails_the_job(self):
        self.responses["repos/example/registry/issues/42"] = "closed"
        self.responses["pr list"] = {"exit": 1}
        for job in ("withdraw", "refresh"):
            with self.subTest(job=job):
                result = self.run_step(job)
                self.assertNotEqual(0, result.returncode)
        self.assertFalse(any(call[:2] in (["pr", "close"], ["workflow", "run"]) for call in self.calls()))

    def test_stale_withdrawal_does_not_close_a_reopened_request(self):
        self.responses["repos/example/registry/issues/42"] = "open"
        result = self.run_step("withdraw")
        self.assertEqual(0, result.returncode, result.stderr)
        self.assertEqual(1, len(self.calls()))

    def test_refresh_updates_existing_proposals_without_reprocessing_issues(self):
        self.responses.update({
            "pr list": [
                {"number": 7, "headRefName": "automation/registry-issue-42", "headRefOid": "approved-sha", "isCrossRepository": False},
                {"number": 8, "headRefName": "automation/registry-issue-43", "headRefOid": "fork-sha", "isCrossRepository": True},
                {"number": 9, "headRefName": "other-change", "headRefOid": "other-sha", "isCrossRepository": False},
            ],
            "pr view": "updated-sha", "workflow run": "",
            "repos/example/registry/compare/base-sha...approved-sha": "1",
            "repos/example/registry/pulls/7/update-branch": "",
        })
        result = self.run_step("refresh")
        self.assertEqual(0, result.returncode, result.stderr)
        self.assertEqual(["api", "--method", "PUT", "repos/example/registry/pulls/7/update-branch",
                          "-f", "expected_head_sha=approved-sha"], self.calls()[2])
        self.assertEqual(["workflow", "run", "validate-registry.yml", "--repo", "example/registry",
                          "--ref", "automation/registry-issue-42"], self.calls()[4])

    def test_refresh_skips_current_proposals_and_continues_after_a_conflict(self):
        self.responses.update({
            "pr list": [
                {"number": number, "headRefName": f"automation/registry-issue-{issue}", "headRefOid": sha, "isCrossRepository": False}
                for number, issue, sha in ((7, 42, "current"), (8, 43, "conflict"), (9, 44, "approved"))
            ],
            "repos/example/registry/compare/base-sha...current": "0",
            "repos/example/registry/compare/base-sha...conflict": "1",
            "repos/example/registry/compare/base-sha...approved": "1",
            "run list": [{"databaseId": 123}],
            "repos/example/registry/pulls/8/update-branch": {"exit": 1},
            "repos/example/registry/pulls/9/update-branch": "",
            "pr view": "updated", "workflow run": "",
        })
        result = self.run_step("refresh")
        self.assertEqual(0, result.returncode, result.stderr)
        self.assertIn("Could not refresh proposal #8", result.stdout)
        dispatches = [call for call in self.calls() if call[:2] == ["workflow", "run"]]
        self.assertEqual(1, len(dispatches))
        self.assertEqual("automation/registry-issue-44", dispatches[0][-1])

    def test_refresh_retries_missing_validation_after_a_completed_branch_update(self):
        self.responses.update({
            "pr list": [{"number": 7, "headRefName": "automation/registry-issue-42",
                         "headRefOid": "current", "isCrossRepository": False}],
            "repos/example/registry/compare/base-sha...current": "0",
            "run list": [], "workflow run": {"exit": 1},
        })
        failed = self.run_step("refresh")
        self.assertNotEqual(0, failed.returncode)
        self.responses["workflow run"] = ""
        (self.root / "calls").write_text("")
        retried = self.run_step("refresh")
        self.assertEqual(0, retried.returncode, retried.stderr)
        self.assertEqual(["workflow", "run", "validate-registry.yml", "--repo", "example/registry",
                          "--ref", "automation/registry-issue-42"], self.calls()[-1])
        lookup = next(call for call in self.calls() if call[:2] == ["run", "list"])
        self.assertEqual("validate-registry.yml", lookup[lookup.index("--workflow") + 1])
        self.assertEqual("current", lookup[lookup.index("--commit") + 1])

    def test_refresh_continues_after_validation_lookup_or_dispatch_errors(self):
        for failure in ("lookup", "recovery dispatch", "updated dispatch"):
            with self.subTest(failure=failure):
                (self.root / "calls").write_text("")
                self.responses.update({
                    "pr list": [
                        {"number": number, "headRefName": f"automation/registry-issue-{issue}",
                         "headRefOid": sha, "isCrossRepository": False}
                        for number, issue, sha in ((7, 42, "first"), (8, 43, "second"))
                    ],
                    "repos/example/registry/compare/base-sha...first": "1" if failure == "updated dispatch" else "0",
                    "repos/example/registry/compare/base-sha...second": "1",
                    "repos/example/registry/pulls/7/update-branch": "",
                    "repos/example/registry/pulls/8/update-branch": "",
                    "run list": {"exit": 1} if failure == "lookup" else [],
                    "pr view": "updated", "workflow run": "",
                    "workflow run validate-registry.yml --repo example/registry --ref automation/registry-issue-42": {"exit": 1},
                })
                result = self.run_step("refresh")
                self.assertNotEqual(0, result.returncode)
                self.assertIn("proposal #7", result.stdout)
                self.assertIn(["api", "--method", "PUT", "repos/example/registry/pulls/8/update-branch",
                               "-f", "expected_head_sha=second"], self.calls())
                self.assertEqual(["workflow", "run", "validate-registry.yml", "--repo", "example/registry",
                                  "--ref", "automation/registry-issue-43"], self.calls()[-1])
