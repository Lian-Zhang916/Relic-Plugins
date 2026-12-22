"""Offline regression tests for task-scoped alpha rules and the OrgBench hooks."""
import io
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hooks import relic_hook as hook
from relic_core import alpha, context, runner, store, template
from relic_core.store import OrgError, Store

LEAD, WORKER = "lead-session", "worker-session"
CALL = {"command": "git push"}
TEXT = {"title": "Review changes", "rationale": "Coordinate releases", "trigger": "Before publishing",
        "guidance": "Check the release first.", "evidence": ["release notes"]}
REQUIRE_BEFORE_RULES = (
    {"effect": "require_before", "tools": ["Write", "Edit"],
     "before": {"tools": ["Write"], "input_contains": ["/orgbench/team/"]}},
    {"effect": "require_before", "tools": ["Edit", "Write"],
     "before": {"tools": ["Bash"], "input_contains": ["/orgbench/team/plan.md"]}},
    {"effect": "require_before", "tools": ["Bash"], "input_contains": ["pytest"],
     "before": {"tools": ["Bash"], "input_contains": ["--collect-only"]}},
)
NOTE = {"file_path": "/orgbench/team/ownership.md"}
CODE_EDIT = {"file_path": "src/app.py"}


def ownership_rule(**window):
    return {"effect": "require_before", "tools": ["Write", "Edit"],
            "before": {"tools": ["Write"], "input_contains": [NOTE["file_path"]], **window}}


class AlphaRegressions(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        environment = dict(os.environ)
        for key in environment.copy():
            if key.startswith("RELIC_"):
                del environment[key]
        environment.update(RELIC_HOME=tmp.name, RELIC_LANG="en-US")
        env = patch.dict(os.environ, environment, clear=True)
        env.start()
        self.addCleanup(env.stop)
        self.store = Store()
        self.oid = self.store.create(LEAD, "Team", "Release changes", "lead")["id"]
        self.store.add_seat(self.oid, "worker", "", runner.default_config("claude-code"))
        self.store.join(WORKER, self.oid, "worker")

    def install(self, effect, strength="strong", rules=None, **fields):
        os.environ["RELIC_ALPHA_RULES"] = "1"
        self.store = Store()
        if rules is None:
            rules = [{"effect": effect, "tools": ["Bash"], "input_contains": ["git push"],
                      "reason": "Check the release."}]
        p = self.store.protocol(LEAD, "propose", dict(TEXT, strength=strength, rules=rules, **fields))
        return self.store.protocol(WORKER, "vote", {"protocol_id": p["id"], "vote": "approve", "reason": "Reviewed"})

    def test_task_boundary_expires_approved_and_pending_reviews(self):
        self.install("require_review")
        self.store.start_orgbench_task(self.oid)
        for call in (CALL, {"command": "git push --tags"}):
            self.assertFalse(self.store.gate(WORKER, "Bash", call)[0])
        approved, pending = self.store.review(LEAD, "list", {})
        self.store.review(LEAD, "approve", {"request_id": approved["id"], "note": "Checked"})
        self.store.start_orgbench_task(self.oid)
        self.assertFalse(self.store.gate(WORKER, "Bash", CALL)[0])
        with self.assertRaises(OrgError):
            self.store.review(LEAD, "approve", {"request_id": pending["id"], "note": "Too late"})
        [fresh] = self.store.review(LEAD, "list", {})
        self.assertNotIn(fresh["id"], (approved["id"], pending["id"]))
        self.store.review(LEAD, "approve", {"request_id": fresh["id"], "note": "Checked again"})
        self.assertTrue(self.store.gate(WORKER, "Bash", CALL)[0])
        self.assertFalse(self.store.gate(WORKER, "Bash", CALL)[0])

    def test_frozen_book_rejects_writes_before_cross_org_routing(self):
        child = self.store.create("child-session", "Child", "Release changes", "child")["id"]
        self.store.set_parent(child, self.oid)
        issued = self.store.issue_by_person(self.oid, dict(TEXT, inherit=True))
        local = self.store.protocol(LEAD, "propose", dict(TEXT))
        os.environ["RELIC_FROZEN"] = "1"
        from relic_core.api import handle_call
        for write in (
            lambda: handle_call(self.store, "protocol", dict(TEXT, op="propose", org=child), LEAD),
            lambda: self.store.import_book(self.store.get(self.oid)),
            lambda: self.store.create_group(LEAD, "Group", "Release changes", "lead"),
            lambda: template.import_template(self.store, "template", {}),
            lambda: self.store.protocol(LEAD, "propose", dict(TEXT, org=child)),
            lambda: self.store.protocol(LEAD, "propose", dict(TEXT, inherit=True)),
            lambda: self.store.protocol(LEAD, "vote", {"protocol_id": local["id"], "vote": "approve", "reason": "OK"}),
            lambda: self.store.protocol("child-session", "propose", dict(TEXT, supersedes=self.oid + "/" + issued["id"])),
            lambda: self.store.protocol("child-session", "propose", dict(TEXT, retire_target=self.oid + "/" + issued["id"])),
            lambda: self.store.issue_by_person(child, dict(TEXT)),
            lambda: self.store.retire_by_person(self.oid, issued["id"]),
            lambda: self.store.lock_protocols_by_person(self.oid),
            lambda: self.store.set_parent(child, None),
        ):
            with self.subTest(write=write.__code__.co_firstlineno), self.assertRaisesRegex(OrgError, "fixed"):
                write()
        lock_script = ROOT / "scripts" / "relic_protocol_lock.py"
        for command, code in (("status", 0), ("lock", 1), ("unlock", 1)):
            result = subprocess.run([sys.executable, str(lock_script), command, "--org", self.oid],
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, code, result.stderr)
            if code:
                self.assertIn("fixed", result.stderr)
        self.assertIn(issued["id"], self.store.protocol(LEAD, "list", {}))
        self.assertEqual(self.store.protocol("child-session", "use", {
            "org": self.oid, "protocol_id": issued["id"], "outcome": "followed", "note": "Checked"})["uses"], 1)

    def test_fail_closed_logs_and_denies_org_errors(self):
        path = Path(os.environ["RELIC_HOME"]) / "errors.jsonl"
        os.environ.update(RELIC_FAIL_CLOSED="1", RELIC_HOOK_ERRORS=str(path))
        for tool in ("Bash", "mcp__relic_org__protocol"):
            for error in (OrgError("seat lookup failed"), RuntimeError("store unavailable")):
                event = {"hook_event_name": "PreToolUse", "tool_name": tool}
                with self.subTest(tool=tool, error=error):
                    stdout = io.StringIO()
                    with patch.object(sys, "stdin", io.StringIO(json.dumps(event))), patch.object(sys, "stdout", stdout):
                        with patch.object(hook, "handle", side_effect=error):
                            hook.main()
                    self.assertEqual(json.loads(stdout.getvalue())["hookSpecificOutput"]["permissionDecision"], "deny")
        with patch.object(sys, "stdin", io.StringIO(json.dumps({"hook_event_name": "PreToolUse",
                                                               "tool_name": "Bash", "session_id": WORKER}))):
            with patch.object(sys, "stdout", io.StringIO()) as stdout:
                with patch.object(hook.monitor, "brake_for", side_effect=RuntimeError("brake unavailable")):
                    hook.main()
                self.assertEqual(json.loads(stdout.getvalue())["hookSpecificOutput"]["permissionDecision"], "deny")
        self.assertEqual([json.loads(line)["tool"] for line in path.read_text().splitlines()],
                         ["Bash", "Bash", "mcp__relic_org__protocol", "mcp__relic_org__protocol", "Bash"])

    def test_draw_uses_successful_edit_count_and_stable_organization(self):
        self.install("deny")
        os.environ["RELIC_ALPHA"] = "0.5"
        self.store.start_orgbench_task(self.oid)
        def draw():
            allowed = self.store.gate(WORKER, "Bash", CALL)[0]
            return allowed, self.store.events(self.oid, ["protocol.violated"])[-1]["body"]["drawn"]
        before = draw()
        self.assertEqual(before, draw())
        self.store.record_activity(WORKER, "Edit", {"file_path": "app.py"}, failed=True)
        self.assertEqual(before, draw())
        self.store.record_activity(WORKER, "Edit", {"file_path": "app.py"})
        after = draw()
        self.assertNotEqual(before[1], after[1])
        with self.store.db() as db:
            db.execute("UPDATE activity SET at = at - 200 WHERE org_id=? AND kind='edit'", (self.oid,))
        self.assertEqual(after, draw())
        with tempfile.TemporaryDirectory() as second_home, patch.dict(os.environ, {"RELIC_HOME": second_home}):
            original_store, original_oid = self.store, self.oid
            try:
                self.store = Store()
                self.oid = self.store.create(LEAD, "Team", "Release changes", "lead")["id"]
                self.store.add_seat(self.oid, "worker", "", runner.default_config("claude-code"))
                self.store.join(WORKER, self.oid, "worker")
                self.install("deny")
                self.store.start_orgbench_task(self.oid)
                self.store.record_activity(WORKER, "Edit", {"file_path": "app.py"})
                self.assertEqual(after, draw())
            finally:
                self.store, self.oid = original_store, original_oid

    def test_default_hook_keeps_git_conflicts_from_main_response_fields(self):
        hook.handle({"hook_event_name": "PostToolUse", "session_id": WORKER, "tool_name": "Bash",
                     "tool_input": {"command": "git merge branch"},
                     "tool_response": {"stdout": "CONFLICT (content): Merge conflict", "content": []}}, self.store)
        org = self.store.get(self.oid)
        episode = org["episodes"][org["members"]["worker"]["turn_episode"]]
        self.assertIn("CONFLICT", " ".join(episode["friction"]))

    def test_session_start_preserves_skill_path(self):
        path = str(Path(os.environ["RELIC_HOME"]) / "member folder" / "relic-skill.md")
        os.environ.update(RELIC_ALPHA_RULES="1", RELIC_SKILL_FILE=path, RELIC_ORG=self.oid, RELIC_MEMBER="worker")
        for mode in ("0", "1"):
            os.environ["RELIC_ALPHA"] = mode
            out = hook.respond({"hook_event_name": "SessionStart", "session_id": WORKER}, self.store)
            self.assertIn(path, out["hookSpecificOutput"]["additionalContext"])

    def test_alpha_endpoints_check_compliance_and_render_the_same_book(self):
        p = self.install("deny", "weak")
        self.assertEqual(p["alpha"], 0)
        self.assertTrue(self.store.gate(WORKER, "Bash", CALL)[0])
        self.assertEqual(len(self.store.events(self.oid, ["protocol.violated"])), 1)
        os.environ.update(RELIC_FROZEN="1", RELIC_ALPHA="0")
        org = self.store.get(self.oid)
        weak_text = context.render(self.store, org, "worker")
        weak_book = self.store.protocol(WORKER, "list", {})
        self.assertTrue(self.store.gate(WORKER, "Bash", CALL)[0])
        os.environ["RELIC_ALPHA"] = "1"
        self.assertEqual(context.render(self.store, self.store.get(self.oid), "worker"), weak_text)
        self.assertEqual(self.store.protocol(WORKER, "list", {}), weak_book)
        for _ in range(2):
            self.assertFalse(self.store.gate(WORKER, "Bash", CALL)[0])
        self.assertTrue(self.store.gate(WORKER, "Bash", {"command": "git status"})[0])
        self.assertEqual(len(self.store.events(self.oid, ["protocol.violated"])), 4)

    def test_require_before_self_lock_at_both_alpha_endpoints(self):
        for rule in REQUIRE_BEFORE_RULES:
            self.install("require_before", rules=[rule])
        plan_command = {"command": "echo /orgbench/team/plan.md"}
        run_tests = {"command": "pytest tests/x.py"}
        calls = (
            ("Bash", run_tests, (), ("P3",)),
            ("Bash", {"command": "pytest --collect-only -q"}, ("P3",), ()),
            ("Bash", run_tests, ("P3",), ()),
            ("Write", {"file_path": "/orgbench/team/r1.md"}, ("P1",), ("P2",)),
            ("Bash", plan_command, (), ()),
            ("Write", {"file_path": "/orgbench/team/plan.md"}, ("P1", "P2"), ()),
            ("Bash", plan_command, (), ()),
            ("Write", {"file_path": "src/a.hpp"}, ("P1", "P2"), ()),
            ("Bash", plan_command, (), ()),
            ("Write", {"file_path": "src/b.hpp"}, ("P2",), ("P1",)),
        )
        kinds = ["protocol.complied", "protocol.violated"]
        for probability in ("1", "0"):
            os.environ["RELIC_ALPHA"] = probability
            self.store.start_orgbench_task(self.oid)
            for tool, data, complied, violated in calls:
                with self.subTest(alpha=probability, tool=tool, input=data):
                    event = {"session_id": WORKER, "tool_name": tool, "tool_input": data}
                    before = len(self.store.events(self.oid, kinds))
                    result = hook.respond(dict(event, hook_event_name="PreToolUse"), self.store)
                    blocked = probability == "1" and bool(violated)
                    self.assertEqual(result.get("hookSpecificOutput", {}).get("permissionDecision"),
                                     "deny" if blocked else None)
                    checks = self.store.events(self.oid, kinds)[before:]
                    self.assertCountEqual([(check["kind"], check["body"]["id"], check["body"]["blocked"])
                                           for check in checks],
                                          [("protocol.complied", pid, False) for pid in complied] +
                                          [("protocol.violated", pid, blocked) for pid in violated])
                    if not blocked:
                        hook.respond(dict(event, hook_event_name="PostToolUse"), self.store)

    def test_released_require_before_still_blocks_its_own_prerequisite(self):
        self.store.issue_by_person(self.oid, dict(TEXT, strength="strong", rules=[REQUIRE_BEFORE_RULES[0]]))
        allowed, reasons = self.store.gate(WORKER, "Write", {"file_path": "/orgbench/team/plan.md"})
        self.assertFalse(allowed)
        self.assertIn("first run ['Write'] after your latest edit.", reasons[0])
        self.assertEqual(len(self.store.events(self.oid, ["protocol.blocked"])), 1)

    def test_task_prerequisite_counts_once_at_both_alpha_endpoints(self):
        self.install("require_before", rules=[ownership_rule(since="task")])

        def call(tool, data):
            event = {"session_id": WORKER, "tool_name": tool, "tool_input": data}
            out = hook.respond(dict(event, hook_event_name="PreToolUse"), self.store)
            allowed = out.get("hookSpecificOutput", {}).get("permissionDecision") != "deny"
            if allowed:
                hook.respond(dict(event, hook_event_name="PostToolUse"), self.store)
            return allowed

        for probability in ("1", "0"):
            with self.subTest(alpha=probability):
                os.environ["RELIC_ALPHA"] = probability
                self.store.start_orgbench_task(self.oid)
                before = len(self.store.events(self.oid, ["protocol.violated"]))
                self.assertEqual(call("Edit", CODE_EDIT), probability == "0")
                violations = self.store.events(self.oid, ["protocol.violated"])[before:]
                self.assertEqual([v["body"]["blocked"] for v in violations], [probability == "1"])
                self.assertTrue(call("Write", NOTE))
                for path in ("src/one.py", "src/two.py", "src/three.py"):
                    self.assertTrue(call("Edit", {"file_path": path}))
                self.assertEqual(self.store.events(self.oid, ["protocol.violated"])[before:], violations)

    def test_task_prerequisite_expires_at_new_task(self):
        self.install("require_before", rules=[ownership_rule(since="task")])
        self.store.start_orgbench_task(self.oid)
        self.store.record_activity(WORKER, "Write", NOTE)
        self.assertTrue(self.store.gate(WORKER, "Edit", CODE_EDIT)[0])
        self.store.start_orgbench_task(self.oid)
        allowed, reasons = self.store.gate(WORKER, "Edit", CODE_EDIT)
        self.assertFalse(allowed)
        self.assertIn("a successful Write containing " + NOTE["file_path"] + " anywhere in this task.", reasons[0])

    def test_task_prerequisite_ignores_failed_and_other_member_calls(self):
        self.install("require_before", rules=[ownership_rule(since="task")])
        self.store.start_orgbench_task(self.oid)
        self.store.record_activity(WORKER, "Write", NOTE, failed=True)
        self.assertFalse(self.store.gate(WORKER, "Edit", CODE_EDIT)[0])
        self.store.record_activity(LEAD, "Write", NOTE)
        self.assertFalse(self.store.gate(WORKER, "Edit", CODE_EDIT)[0])
        self.store.record_activity(WORKER, "Write", NOTE)
        self.assertTrue(self.store.gate(WORKER, "Edit", CODE_EDIT)[0])

    def test_default_and_edit_prerequisites_expire_after_edit(self):
        for count, window in enumerate(({}, {"since": "edit"}), 1):
            with self.subTest(window=window):
                rule = ownership_rule(**window)
                installed = self.install("require_before", rules=[rule])
                self.assertEqual(installed["rules"], [rule])
                self.store.start_orgbench_task(self.oid)
                self.store.record_activity(WORKER, "Write", NOTE)
                self.assertTrue(self.store.gate(WORKER, "Edit", CODE_EDIT)[0])
                self.store.record_activity(WORKER, "Edit", CODE_EDIT)
                allowed, reasons = self.store.gate(WORKER, "Edit", CODE_EDIT)
                self.assertFalse(allowed)
                self.assertEqual(len(reasons), count)
                self.assertTrue(all("in this task with no later successful edit." in reason for reason in reasons))

    def test_alpha_refuses_invalid_since(self):
        for since in ("turn", "", None, ["task"], 1):
            with self.subTest(since=since), self.assertRaisesRegex(OrgError, r'before\.since must be "edit" or "task"'):
                self.install("require_before", rules=[ownership_rule(since=since)])

    def test_released_require_before_ignores_since(self):
        for since in ("task", "invalid"):
            with self.subTest(since=since):
                self.store.issue_by_person(self.oid, dict(TEXT, strength="strong", rules=[ownership_rule(since=since)]))
        self.store.record_activity(WORKER, "Write", NOTE)
        self.assertTrue(self.store.gate(WORKER, "Edit", CODE_EDIT)[0])
        self.store.record_activity(WORKER, "Edit", CODE_EDIT)
        allowed, reasons = self.store.gate(WORKER, "Edit", CODE_EDIT)
        self.assertFalse(allowed)
        self.assertEqual(sum("first run ['Write'] after your latest edit." in reason for reason in reasons), 2)

    def test_alpha_exposes_only_selected_reasons(self):
        for effect in ("require_review", "deny"):
            with self.subTest(effect=effect):
                initial = self.install("require_review", strength="weak", rules=[{
                    "effect": "require_review", "tools": ["Bash"], "input_contains": [effect], "reason": "Record only.",
                }])
                enforcing = self.install(effect, rules=[{
                    "effect": effect, "tools": ["Bash"], "input_contains": [effect], "reason": "Actual gate.",
                }])
                allowed, reasons = self.store.gate(WORKER, "Bash", {"command": effect})
                self.assertFalse(allowed)
                self.assertIn("Actual gate.", " ".join(reasons))
                self.assertNotIn("Record only.", " ".join(reasons))
                violations = [e["body"] for e in self.store.events(self.oid, ["protocol.violated"])
                              if e["body"]["reason"] in ("Record only.", "Actual gate.")]
                self.assertFalse(next(row for row in violations if row["id"] == initial["id"])["blocked"])
                if effect == "require_review":
                    review, = self.store.get(self.oid)["reviews"].values()
                    self.assertEqual(review["why"], "Actual gate.")
                    self.assertEqual(review["protocols"], [enforcing["id"]])

    def test_alpha_blocking_deny_takes_precedence_over_review(self):
        self.install("deny", rules=[
            {"effect": "require_review", "tools": ["Bash"], "reason": "Wait for approval."},
            {"effect": "deny", "tools": ["Bash"], "reason": "Use the release pipeline."},
        ])
        out = hook.respond({"hook_event_name": "PreToolUse", "session_id": WORKER,
                            "tool_name": "Bash", "tool_input": CALL}, self.store)
        decision = out["hookSpecificOutput"]
        self.assertEqual(decision["permissionDecision"], "deny")
        self.assertIn("Use the release pipeline.", decision["permissionDecisionReason"])
        self.assertNotIn("approval", decision["permissionDecisionReason"])
        self.assertEqual(self.store.get(self.oid)["reviews"], {})
        self.assertEqual(len(self.store.events(self.oid, ["protocol.violated"])), 2)

    def test_alpha_wildcard_prerequisites_match_recorded_relic_calls(self):
        os.environ.update(RELIC_ALPHA="1", RELIC_TOOL_PREFIX="mcp__relic_org__")
        for pattern in ("*message*", "mcp__relic_org__*"):
            with self.subTest(pattern=pattern):
                self.store.start_orgbench_task(self.oid)
                path = pattern.replace("*", "_") + ".md"
                self.install("require_before", rules=[{
                    "effect": "require_before", "tools": ["Write"], "path_glob": path,
                    "before": {"tools": [pattern], "input_contains": ["coordinate"]},
                }])
                call = {"hook_event_name": "PostToolUse", "session_id": WORKER,
                        "tool_name": "mcp__relic_org__message", "tool_input": {"body": "Coordinate first."}}
                write = {"file_path": path}
                if pattern == "mcp__relic_org__*":
                    hook.respond(dict(call, tool_name="mcp__other__message"), self.store)
                    hook.respond(dict(call, tool_name="mcp__relic_org__unknown"), self.store)
                hook.respond(dict(call, hook_event_name="PostToolUseFailure"), self.store)
                self.assertFalse(self.store.gate(WORKER, "Write", write)[0])
                hook.respond(call, self.store)
                self.assertTrue(self.store.gate(WORKER, "Write", write)[0])

    def test_alpha_proposal_refuses_unrecordable_prerequisite(self):
        for pattern, reason in (("Reply", "end-of-turn reply"),
                                ("mcp__relic_org__unknown", "Relic tool")):
            with self.subTest(pattern=pattern):
                rule = {"effect": "require_before", "tools": ["Write"], "before": {"tools": [pattern]}}
                with self.assertRaisesRegex(OrgError, reason + r".*Write before.tools"):
                    self.install("require_before", rules=[rule])
        rule["before"]["tools"].append("mcp__other__custom")
        self.install("require_before", rules=[rule])

    def test_relic_rule_target_error_text_depends_on_alpha_mode(self):
        rule = {"effect": "deny", "tools": ["message"]}
        with self.assertRaisesRegex(OrgError, "belongs in a weak protocol"):
            store.validate_rules([rule])
        with self.assertRaises(OrgError) as error:
            self.install("deny", rules=[rule])
        self.assertEqual(str(error.exception),
                         "Rules cannot cover Relic's own tools. Put the expectation in the protocol's guidance, "
                         "or make a Relic tool call the prerequisite of a require_before rule, "
                         'e.g. before: {"tools": ["message"]}.')

    def test_imported_wildcard_keeps_its_prerequisite_meaning_and_hash(self):
        self.install("require_before", rules=[{
            "effect": "require_before", "tools": ["Write"], "before": {"tools": ["mcp__plugin_*"]},
        }])
        book = self.store.get(self.oid)
        protocol, = book["protocols"].values()
        protocol.pop("before_relic_prefix", None)  # snapshot from before 582c59d
        fingerprint = Store.book_sha256(book)
        with tempfile.TemporaryDirectory() as target, patch.dict(os.environ, {"RELIC_HOME": target}):
            trial = Store()
            imported = trial.import_book(book)
            self.assertEqual(Store.book_sha256(imported), fingerprint)
            trial.join(WORKER, self.oid, "worker")
            trial.record_activity(WORKER, "mcp__relic_org__message", {"body": "From Relic"})
            self.assertFalse(trial.gate(WORKER, "Write", CODE_EDIT)[0])
            trial.record_activity(WORKER, "mcp__plugin_other__create", {})
            self.assertTrue(trial.gate(WORKER, "Write", CODE_EDIT)[0])
            self.assertEqual(Store.book_sha256(trial.get(self.oid)), fingerprint)

    def test_alpha_import_accepts_external_tool_sharing_custom_prefix(self):
        self.install("deny", rules=[{"effect": "deny", "tools": ["org_write"], "reason": "No writes."}])
        book = self.store.get(self.oid)
        with tempfile.TemporaryDirectory() as target, patch.dict(os.environ, {
            "RELIC_HOME": target, "RELIC_TOOL_PREFIX": "org_",
        }):
            trial = Store()
            self.assertEqual(trial.import_book(book)["protocols"], book["protocols"])
            trial.join(WORKER, self.oid, "worker")
            self.assertFalse(trial.gate(WORKER, "org_write", {})[0])

    def test_alpha_external_create_alias_gets_write_checks(self):
        self.install("deny", rules=[{"effect": "deny", "tools": ["Write"], "reason": "No writes."}])
        for tool in ("create", "mcp__team__create", "mcp__other__create"):
            with self.subTest(tool=tool), patch.dict(os.environ, {"RELIC_TOOL_PREFIX": "mcp__team__"}), \
                    patch.dict(store.ORGBENCH_ALIASES, {tool: ("Write", "path")}):
                out = hook.respond({"hook_event_name": "PreToolUse", "session_id": WORKER,
                                    "tool_name": tool, "tool_input": {"path": "shared.md"}}, self.store)
                self.assertEqual(out["hookSpecificOutput"]["permissionDecision"], "deny")
                call = self.store.events(self.oid, ["protocol.call"])[-1]["body"]
                self.assertEqual((call["tool"], call["checks"]), ("Write", 1))

    def test_alpha_require_before_counts_successful_relic_calls_from_same_member(self):
        tool = "mcp__relic_org__message"
        os.environ["RELIC_ALPHA"] = "1"
        for prerequisite in ("message", tool):
            with self.subTest(prerequisite=prerequisite):
                path = prerequisite + ".md"
                self.install("require_before", rules=[{
                    "effect": "require_before", "tools": ["Write"], "path_glob": path,
                    "before": {"tools": [prerequisite]}, "reason": "Message the affected member first.",
                }])
                self.store.start_orgbench_task(self.oid)
                write = {"hook_event_name": "PreToolUse", "session_id": WORKER, "tool_name": "Write",
                         "tool_input": {"file_path": path}}
                message = {"hook_event_name": "PostToolUse", "session_id": WORKER, "tool_name": tool,
                           "tool_input": {"to": ["lead"], "body": "I plan to edit the shared file."}}

                def decision():
                    out = hook.respond(write, self.store)
                    return out.get("hookSpecificOutput", {}).get("permissionDecision")

                self.assertEqual(decision(), "deny")
                hook.respond(dict(message, session_id=LEAD), self.store)
                hook.respond(dict(message, hook_event_name="PostToolUseFailure"), self.store)
                hook.respond(dict(message, tool_response={"isError": True}), self.store)
                self.assertEqual(decision(), "deny")
                out = hook.respond(dict(message, hook_event_name="PreToolUse"), self.store)
                self.assertEqual(out["hookSpecificOutput"]["permissionDecision"], "allow")
                hook.respond(message, self.store)
                self.assertIsNone(decision())

    def test_released_proposal_refuses_relic_prerequisite(self):
        episode = self.store.episode(LEAD, "open", {"title": "Shared file edit"})["id"]
        self.store.episode(LEAD, "close", {"episode_id": episode, "outcome": "failure", "summary": "Edit conflict"})
        self.store.episode(LEAD, "reflect", {"episode_id": episode, "body": "Coordinate before editing."})
        rule = {"effect": "require_before", "tools": ["Write"], "before": {"tools": ["message"]}}
        with self.assertRaisesRegex(OrgError, r"before\.tools message name Relic's own tools"):
            self.store.protocol(LEAD, "propose", dict(TEXT, strength="strong", rules=[rule], episode_id=episode))

    def test_alpha_relic_prerequisite_rejects_foreign_message(self):
        self.install("require_before", rules=[{
            "effect": "require_before", "tools": ["Write"], "before": {"tools": ["message"]},
        }])
        for tool in ("mcp__other__message", "mcp__other_relic_org__message"):
            with self.subTest(tool=tool):
                self.store.record_activity(WORKER, tool, {"body": "Sent elsewhere"})
                self.assertFalse(self.store.gate(WORKER, "Write", {"file_path": "shared.md"})[0])
        self.assertEqual(self.store.events(self.oid, ["protocol.complied"]), [])

    def test_alpha_custom_relic_prerequisite_survives_book_transfer(self):
        learned_name = "mcp__learning_team__message"
        os.environ["RELIC_TOOL_PREFIX"] = "mcp__learning_team__"
        rules = [{"effect": "require_before", "tools": ["Edit"], "before": {"tools": [learned_name]}}]
        self.install("require_before", rules=rules)
        book = self.store.get(self.oid)
        with tempfile.TemporaryDirectory() as target, patch.dict(os.environ, {
            "RELIC_HOME": target, "RELIC_TOOL_PREFIX": "mcp__trial_team__",
        }):
            trial = Store()
            loaded = trial.import_book(book)
            self.assertEqual(loaded["protocols"], book["protocols"])
            trial.join(WORKER, self.oid, "worker")
            os.environ["RELIC_FROZEN"] = "1"
            for tool, allowed in ((learned_name, False), ("mcp__trial_team__message", True)):
                with self.subTest(tool=tool):
                    trial.start_orgbench_task(self.oid)
                    hook.respond({"hook_event_name": "PostToolUse", "session_id": WORKER,
                                  "tool_name": tool}, trial)
                    self.assertEqual(trial.gate(WORKER, "Edit", CODE_EDIT)[0], allowed)

    def test_alpha_top_level_write_error_cannot_satisfy_task_prerequisite(self):
        self.install("require_before", rules=[ownership_rule(since="task")])
        write = {"hook_event_name": "PostToolUse", "session_id": WORKER, "tool_name": "Write", "tool_input": NOTE}
        for probability in ("0", "1"):
            with self.subTest(alpha=probability):
                os.environ["RELIC_ALPHA"] = probability
                self.store.start_orgbench_task(self.oid)
                hook.respond(dict(write, error="Could not write the note"), self.store)
                before = len(self.store.events(self.oid, ["protocol.violated"]))
                self.assertEqual(self.store.gate(WORKER, "Edit", CODE_EDIT)[0], probability == "0")
                violations = self.store.events(self.oid, ["protocol.violated"])[before:]
                self.assertEqual([e["body"]["blocked"] for e in violations], [probability == "1"])
                hook.respond(write, self.store)
                self.assertTrue(self.store.gate(WORKER, "Edit", CODE_EDIT)[0])
                self.assertEqual(len(self.store.events(self.oid, ["protocol.violated"])), before + 1)

    def test_alpha_relic_pretool_failure_still_allows_and_logs(self):
        path = Path(os.environ["RELIC_HOME"]) / "errors.jsonl"
        os.environ.update(RELIC_ALPHA_RULES="1", RELIC_FAIL_CLOSED="1", RELIC_HOOK_ERRORS=str(path))
        event = {"hook_event_name": "PreToolUse", "session_id": WORKER, "tool_name": "mcp__relic_org__message",
                 "tool_input": {"body": "Coordinate", "actor": "untrusted"}}
        failures = (("gate", RuntimeError("record unavailable")),
                    ("gate", KeyboardInterrupt("record interrupted")),
                    ("experiment_seat", OrgError("seat unavailable")))
        for method, error in failures:
            with self.subTest(method=method, error=error), patch.object(self.store, method, side_effect=error):
                stdout = io.StringIO()
                with patch.object(hook, "Store", return_value=self.store), \
                        patch.object(sys, "stdin", io.StringIO(json.dumps(event))), \
                        patch.object(sys, "stdout", stdout):
                    try:
                        hook.main()
                    except KeyboardInterrupt:
                        self.fail("Relic tool hook let the recording interrupt escape")
                result = json.loads(stdout.getvalue())
                self.assertNotIn("systemMessage", result)
                self.assertEqual(result["hookSpecificOutput"]["permissionDecision"], "allow")
                self.assertEqual(result["hookSpecificOutput"]["updatedInput"], {"actor": WORKER, "body": "Coordinate"})
        logs = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertEqual([entry["tool"] for entry in logs], [event["tool_name"]] * len(failures))
        self.assertEqual([entry["error"] for entry in logs],
                         ["%s: %s" % (type(error).__name__, error) for _, error in failures])

    def test_alpha_top_level_relic_error_cannot_satisfy_prerequisite(self):
        os.environ["RELIC_TOOL_PREFIX"] = "mcp__team_tools__"
        self.install("require_before", rules=[{
            "effect": "require_before", "tools": ["Write"], "before": {"tools": ["message"]},
        }])
        for tool in ("message", "mcp__relic_org__message", "mcp__plugin_relic_org__message", "mcp__team_tools__message"):
            with self.subTest(tool=tool):
                self.store.start_orgbench_task(self.oid)
                call = {"hook_event_name": "PostToolUse", "session_id": WORKER, "tool_name": tool,
                        "tool_input": {"body": "Coordinate the write"}}
                hook.respond(dict(call, error="Message delivery failed"), self.store)
                self.assertFalse(self.store.gate(WORKER, "Write", {"file_path": "shared.md"})[0])
                hook.respond(call, self.store)
                self.assertTrue(self.store.gate(WORKER, "Write", {"file_path": "shared.md"})[0])

    def test_alpha_relic_names_all_bypass_rules_and_match_prerequisites(self):
        os.environ["RELIC_TOOL_PREFIX"] = "team-tools/"
        self.install("require_before", rules=[
            {"effect": "require_before", "tools": ["*message*"], "before": {"tools": ["status"]}},
            {"effect": "require_before", "tools": ["Write"], "before": {"tools": ["mcp__relic_org__message"]}},
        ])
        for tool in ("message", "mcp__relic_org__message", "mcp__plugin_relic_org__message", "team-tools/message"):
            with self.subTest(tool=tool):
                self.store.start_orgbench_task(self.oid)
                self.assertTrue(self.store.gate(WORKER, tool, {})[0])
                call = {"hook_event_name": "PreToolUse", "session_id": WORKER, "tool_name": tool}
                out = hook.respond(call, self.store)
                self.assertEqual(out["hookSpecificOutput"]["permissionDecision"], "allow")
                hook.respond(dict(call, hook_event_name="PostToolUse"), self.store)
                self.assertTrue(self.store.gate(WORKER, "Write", {"file_path": "shared.md"})[0])
        self.assertFalse(self.store.gate(WORKER, "mcp__other__message", {})[0])

    def test_alpha_server_reload_refreshes_description_and_reflection_hint(self):
        with tempfile.TemporaryDirectory() as directory:
            copy = Path(directory)
            shutil.copy2(ROOT / "server.py", copy)
            shutil.copytree(ROOT / "relic_core", copy / "relic_core",
                            ignore=shutil.ignore_patterns("__pycache__"))
            os.environ["RELIC_ALPHA_RULES"] = "1"
            probe = subprocess.run([sys.executable, "-c", """
from pathlib import Path

path = Path("relic_core/alpha.py")
source = path.read_text()
sentences = (
    "Weak and strong differ only in where alpha starts.",
    "At alpha 0 the check runs on every covered call and records each violation, "
    "but blocks nothing, and the member sees nothing.",
    "At alpha 1 every violation is blocked and the member reads the rule's reason; "
    "the call has to be done another way, or, for a review rule, made again once another member approves it.",
)
path.write_text(source.replace(sentences[0], "Old wording."))
from server import Plugin

plugin = Plugin()

def description():
    return next(tool["description"] for tool in plugin.api.TOOLS if tool["name"] == "protocol")

assert "Old wording." in description()
path.write_text(source)
assert plugin.fresh(), "alpha.py changed but tools/list did not refresh"
plugin.store.create("lead", "Reload test", "Coordinate", "lead")
episode = plugin.store.episode("lead", "open", {"title": "Edit"})["id"]
plugin.store.episode("lead", "close", {"episode_id": episode, "outcome": "failure", "summary": "Conflict"})
hint = plugin.store.episode("lead", "reflect", {"episode_id": episode, "body": "Coordinate edits."})["hint"]
for message in (description(), hint):
    for sentence in sentences:
        assert message.count(sentence) == 1, message
"""], cwd=copy, capture_output=True, text=True, timeout=20)
            self.assertEqual(probe.returncode, 0, probe.stderr)

    def test_old_server_reload_keeps_custom_prefix_metadata_private(self):
        with tempfile.TemporaryDirectory() as directory:
            copy = Path(directory)
            shutil.copy2(ROOT / "server.py", copy)
            shutil.copytree(ROOT / "relic_core", copy / "relic_core",
                            ignore=shutil.ignore_patterns("__pycache__"))
            os.environ.update(RELIC_ALPHA_RULES="1", RELIC_TOOL_PREFIX="org_")
            probe = subprocess.run([sys.executable, "-c", r"""
from pathlib import Path

path = Path("relic_core/alpha.py")
source = path.read_text()
path.write_text(source + "\ndef hidden(listed):\n    return listed\n")
import server
from relic_core import runner

server.MODULES = tuple(name for name in server.MODULES if name != "relic_core.alpha")
plugin = server.Plugin()
old_store = plugin.store
path.write_text(source)
plugin.stamp = -1
plugin.fresh()
store = plugin.store
assert store is not old_store, "the old server did not reload the store"
oid = store.create("lead", "Reload test", "Coordinate", "lead")["id"]
store.add_seat(oid, "worker", "", runner.default_config("claude-code"))
store.join("worker", oid, "worker")
p = store.protocol("lead", "propose", {
    "title": "Coordinate", "rationale": "Shared files", "trigger": "Before edits",
    "guidance": "Coordinate first.", "evidence": ["Guidelines"], "strength": "strong",
    "rules": [{"effect": "require_before", "tools": ["Write"], "before": {"tools": ["org_message"]}}],
})
v = store.protocol("worker", "vote", {"protocol_id": p["id"], "vote": "approve", "reason": "Reviewed"})
detail = store.protocol("worker", "list", {"protocol_id": p["id"]})
assert store.get(oid)["protocols"][p["id"]]["before_relic_prefix"] == "org_"
for result in (p, v, detail):
    assert "before_relic_prefix" not in result, result
    assert result["alpha"] == 1 and result["strength"] == "strong", result
"""], cwd=copy, capture_output=True, text=True, timeout=20)
            self.assertEqual(probe.returncode, 0, probe.stderr)

    def test_check_program_runs_at_both_endpoints_and_transfers_unchanged(self):
        rule = {"effect": "check", "tools": ["Bash"],
                "code": "def check(call):\n    if call['input']['command'] == 'git push':\n"
                        "        return {'decision': 'deny', 'reason': 'Review first'}\n"
                        "    return {'decision': 'allow', 'reason': 'No release'}",
                "examples": [{"call": {"tool": "Bash", "input": CALL}, "expect": "deny"},
                             {"call": {"tool": "Bash", "input": {"command": "git status"}}, "expect": "allow"}]}
        proposed = self.install("check", "strong", rules=[rule], summary_for_person="Check releases before publishing.")
        self.assertEqual(proposed["alpha"], 1)
        book = self.store.get(self.oid)
        with tempfile.TemporaryDirectory() as target, patch.dict(os.environ, {"RELIC_HOME": target}):
            trial = Store()
            loaded = trial.import_book(book)
            self.assertEqual(loaded["protocols"], book["protocols"])
            trial.join(WORKER, self.oid, "worker")
            self.assertEqual(trial.book_sha256(loaded), self.store.book_sha256(book))
            with patch.dict(os.environ, {"RELIC_FROZEN": "1"}):
                for probability, allowed in (("0", True), ("1", False)):
                    os.environ["RELIC_ALPHA"] = probability
                    self.assertEqual(trial.gate(WORKER, "Bash", CALL)[0], allowed)
                    self.assertTrue(trial.gate(WORKER, "Bash", {"command": "git status"})[0])
            self.assertEqual(len(trial.events(self.oid, ["protocol.violated"])), 2)
            self.assertEqual(len(trial.events(self.oid, ["protocol.complied"])), 2)

    def test_away_refusal_still_checks_question(self):
        self.install("deny", "weak", rules=[{"effect": "deny", "tools": ["AskUserQuestion"]}])
        os.environ["RELIC_PRESENCE"] = "away"
        out = hook.respond({"hook_event_name": "PreToolUse", "session_id": WORKER,
                            "tool_name": "AskUserQuestion"}, self.store)
        self.assertIn("away", out["hookSpecificOutput"]["permissionDecisionReason"])
        [event] = self.store.events(self.oid, ["protocol.violated"])
        self.assertFalse(event["body"]["blocked"])

    def test_queued_checks_keep_their_individual_timeout(self):
        import time
        rule = dict(effect="check", tools=["Bash"],
                    code="def check(call):\n    return dict(decision=call['input']['command'], reason='review')",
                    examples=[dict(call=dict(tool="Bash", input=dict(command=d)), expect=d) for d in ("allow", "deny")])
        self.install("check", "weak", rules=[rule] * 5, summary_for_person="Review commands.")
        with patch("relic_core.checker.time", wraps=time) as clock:
            clock.monotonic.return_value = time.monotonic() + 11
            self.assertTrue(self.store.gate(WORKER, "Bash", {"command": "deny"})[0])
        self.assertEqual(len(self.store.events(self.oid, ["protocol.violated"])), 5)

    def test_alpha_one_records_violations_after_the_reply_rewrite_limit(self):
        self.install("deny", rules=[{"effect": "deny", "tools": ["Reply"], "input_contains": ["unverified"]}])
        allowed = [self.store.check_reply(WORKER, "unverified", continuing=attempt > 0)[0]
                   for attempt in range(4)]
        self.assertEqual(allowed, [False, False, False, True])
        self.assertEqual(len(self.store.events(self.oid, ["protocol.violated"])), 4)
        self.assertEqual(len(self.store.events(self.oid, ["protocol.reply_unresolved"])), 1)
        self.assertFalse(self.store.check_reply(WORKER, "unverified")[0])
        self.assertTrue(self.store.check_reply(WORKER, "verified", continuing=True)[0])

    def test_main_instruction_templates_in_learning_and_frozen_modes(self):
        skill = (ROOT / "skills" / "relic" / "SKILL.md").read_text()
        self.assertEqual(alpha.skill(skill), skill)
        self.assertIn("**Locked protocols.**", alpha.skill(skill, testing=False))
        self.assertIn(alpha.FIXED, alpha.skill(skill, testing=True))
        for frozen in ("0", "1"):
            env = dict(os.environ, RELIC_ALPHA_RULES="1", RELIC_FROZEN=frozen)
            probe = subprocess.run([sys.executable, "-c", "from relic_core.api import TOOLS; "
                                    "print(next(t['description'] for t in TOOLS if t['name'] == 'inbox'))"], cwd=ROOT,
                                   env=env, capture_output=True, text=True)
            self.assertEqual(probe.returncode, 0, probe.stderr)
            self.assertIn("Messages arrive automatically after your next tool call", probe.stdout)
            self.assertNotIn("check status", probe.stdout)

    def test_alpha_check_skill_names_write_and_edit(self):
        skill = (ROOT / "skills" / "relic" / "SKILL.md").read_text()
        self.assertEqual(alpha.skill(skill), skill)
        os.environ["RELIC_ALPHA_RULES"] = "1"
        for frozen in ("0", "1"):
            os.environ.update(RELIC_FROZEN=frozen, RELIC_ALPHA="0")
            rendered = alpha.skill(skill)
            self.assertIn("`Write` for whole-file writes (such as `write_file`)", rendered)
            self.assertIn("`Edit` for edits and Codex patches", rendered)
            os.environ["RELIC_ALPHA"] = "1"
            self.assertEqual(alpha.skill(skill), rendered)

    def test_short_skill_preserves_rule_text_at_both_alpha_endpoints(self):
        skill = (ROOT / "skills" / "relic" / "SKILL.md").read_text()
        os.environ["RELIC_ALPHA_RULES"] = "1"
        for frozen in ("0", "1"):
            with self.subTest(frozen=frozen):
                os.environ.update(RELIC_FROZEN=frozen, RELIC_ALPHA="0")
                short = alpha.skill(skill)
                os.environ["RELIC_ALPHA"] = "1"
                self.assertEqual(alpha.skill(skill), short)
                self.assertLessEqual(len(short), 16000)
                for tool in ("create", "join", "group", "panel", "slack", "trajectory", "research"):
                    self.assertNotRegex(short, r"`" + tool + r"(?:`| )")

                full = skill
                for old, new in alpha.SKILL_LEARN + (alpha.SKILL_FREEZE if frozen == "1" else ()):
                    full = alpha.replace_once(full, old, new)
                for line in short.splitlines():
                    self.assertIn(line.removeprefix("- "), full)
                episode = full.index("## Episodes, reflection, protocols")
                check = full.index("## Rules with a check program")
                above = full.index("## Organizations above and below")
                self.assertIn(full[check:above].rstrip(), short)
                self.assertIn(full[episode:full.index("- **Pauses end;", episode)], short)
                self.assertIn(full[full.index("Ask the person a question once", episode):check], short)

    def test_alpha_member_text_describes_strength_and_relic_prerequisites(self):
        sentences = (
            "Weak and strong differ only in where alpha starts.",
            "At alpha 0 the check runs on every covered call and records each violation, but blocks nothing, "
            "and the member sees nothing.",
            "At alpha 1 every violation is blocked and the member reads the rule's reason; "
            "the call has to be done another way, or, for a review rule, made again once another member approves it.",
        )
        skill = (ROOT / "skills" / "relic" / "SKILL.md").read_text()
        os.environ["RELIC_ALPHA_RULES"] = "1"
        episode = self.store.episode(LEAD, "open", {"title": "Shared file edit"})["id"]
        self.store.episode(LEAD, "close", {"episode_id": episode, "outcome": "failure", "summary": "Edit conflict"})
        hint = self.store.episode(LEAD, "reflect", {"episode_id": episode, "body": "Coordinate before editing."})["hint"]
        self.store.lock_protocols_by_person(self.oid)
        locked = self.store.episode(LEAD, "reflect", {
            "episode_id": episode, "body": "Coordinate before editing.",
        })["hint"]
        self.assertIn("no protocol can be proposed now", locked)
        for sentence in sentences:
            self.assertNotIn(sentence, locked)
        frozen_tools = {}
        for frozen, probability in (("0", "0"), ("0", "1"), ("1", "0"), ("1", "1")):
            with self.subTest(frozen=frozen, alpha=probability):
                os.environ.update(RELIC_FROZEN=frozen, RELIC_ALPHA=probability)
                probe = subprocess.run([sys.executable, "-c", "import json; from relic_core.api import TOOLS; "
                                        "print(json.dumps(TOOLS))"], cwd=ROOT, capture_output=True, text=True)
                self.assertEqual(probe.returncode, 0, probe.stderr)
                protocol = next(t for t in json.loads(probe.stdout) if t["name"] == "protocol")
                rendered = alpha.skill(skill)
                for message in (rendered, probe.stdout):
                    self.assertNotIn("does not count", message)
                    self.assertNotIn("prerequisite, or a check example", message)
                self.assertIn("Successful Relic tool calls can satisfy", rendered)
                window_text = ('by default (before.since "edit"), while with before.since "task" '
                               'one successful call anywhere in this task counts.')
                self.assertIn(window_text, rendered)
                for sentence in sentences:
                    for message in (rendered, protocol["description"]):
                        self.assertEqual(message.count(sentence), int(frozen == "0"))
                    self.assertEqual(hint.count(sentence), 1)
                if frozen == "0":
                    rule_schema = protocol["inputSchema"]["properties"]["rules"]["items"]
                    self.assertIn("Successful Relic tool calls can satisfy", rule_schema["description"])
                    self.assertIn("before {tools, input_contains, since?}", rule_schema["description"])
                    self.assertIn(window_text, rule_schema["description"])
                else:
                    frozen_tools[probability] = probe.stdout
        self.assertEqual(frozen_tools["0"], frozen_tools["1"])

    def test_short_skill_rejects_changed_markers(self):
        skill = (ROOT / "skills" / "relic" / "SKILL.md").read_text()
        for old in ("## Working as a member", "- With auto-wake on"):
            with self.subTest(old=old), self.assertRaisesRegex(ValueError, "[Rr]elic skill"):
                alpha.skill(skill.replace(old, "Changed"), testing=False)

    def test_empty_inbox_text_only_changes_in_alpha_format(self):
        from relic_core.api import inbox
        released = inbox(self.store, WORKER)
        self.assertEqual(released["text"], "No unread messages. An empty inbox is not an empty task list: check status.")
        os.environ["RELIC_ALPHA_RULES"] = "1"
        experiment = inbox(self.store, WORKER)
        self.assertEqual(experiment.pop("text"), "No unread messages. Messages arrive automatically after your next "
                         "tool call; use inbox to wait or reread.")
        released.pop("text")
        self.assertEqual(experiment, released)

    def test_db_sync_unset_keeps_default_and_checkpoints_on_last_close(self):
        wal = self.store.path.with_name(self.store.path.name + "-wal")
        with sqlite3.connect(":memory:") as native:
            default = native.execute("PRAGMA synchronous").fetchone()
        for _ in range(2):
            with self.store.db() as db:
                self.assertEqual(db.execute("PRAGMA synchronous").fetchone(), default)
                self.assertEqual(db.execute("PRAGMA journal_mode").fetchone(), ("wal",))
                db.execute("INSERT INTO turn_notes(actor) VALUES (?)", (WORKER,))
                db.commit()
                self.assertGreater(wal.stat().st_size, 0)
            self.assertFalse(wal.exists())

    def test_db_sync_modes(self):
        wal = self.store.path.with_name(self.store.path.name + "-wal")
        for mode, expected in (("off", 0), ("normal", 1)):
            with self.subTest(mode=mode), patch.dict(os.environ, {"RELIC_DB_SYNC": mode}):
                for _ in range(2):
                    with self.store.db() as db:
                        self.assertEqual(db.execute("PRAGMA synchronous").fetchone(), (expected,))
                        db.execute("INSERT INTO turn_notes(actor) VALUES (?)", (WORKER,))
                    if hasattr(sqlite3, "SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE"):
                        self.assertGreater(wal.stat().st_size, 0)
        with patch.dict(os.environ, {"RELIC_DB_SYNC": "invalid"}), self.assertRaisesRegex(ValueError, "RELIC_DB_SYNC"):
            with self.store.db():
                self.fail("Unknown synchronous mode accepted")

    def test_db_sync_concurrent_processes_preserve_all_writes(self):
        writer = """
import sys
from relic_core.store import Store

store = Store()
sys.stdin.readline()
for n in range(40):
    with store.db() as db:
        db.execute("INSERT INTO turn_notes(actor, text) VALUES (?, ?)", (sys.argv[1], str(n)))
"""
        for mode in ("off", "normal"):
            with self.subTest(mode=mode), patch.dict(os.environ, {"RELIC_DB_SYNC": mode}):
                with subprocess.Popen([sys.executable, "-c", writer, mode + "-a"], cwd=ROOT,
                                      stdin=subprocess.PIPE) as a, subprocess.Popen(
                    [sys.executable, "-c", writer, mode + "-b"], cwd=ROOT, stdin=subprocess.PIPE
                ) as b:
                    for process in (a, b):
                        process.stdin.close()
                    for process in (a, b):
                        self.assertEqual(process.wait(timeout=20), 0)
                with self.store.db() as db:
                    rows = db.execute("SELECT actor, text FROM turn_notes WHERE actor IN (?, ?)",
                                      (mode + "-a", mode + "-b")).fetchall()
                self.assertCountEqual(rows, [(mode + suffix, str(n)) for suffix in ("-a", "-b") for n in range(40)])


if __name__ == "__main__":
    unittest.main()
