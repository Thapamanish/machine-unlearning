"""Exercise real subprocess execution and restart behavior without ML dependencies."""
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("runner", ROOT / "scripts/auto_runner.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class RunnerTests(unittest.TestCase):
    def test_preflight_is_executed_only_once(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "scripts").mkdir()
            shutil.copy(ROOT / "scripts/inspect_environment.py", root / "scripts")
            (root / "coordination").mkdir()
            (root / "coordination/jobs.json").write_text(json.dumps({
                "jobs": [{"id": "preflight_test", "type": "preflight", "timeout_seconds": 30}]}))
            with patch.object(runner, "ROOT", root), patch.object(sys, "argv", ["runner", "--once", "--no-sync"]):
                runner.main()
                log = root / "coordination/results/preflight_test.log"
                modified = log.stat().st_mtime_ns
                data = json.loads(log.read_text())
                self.assertIn("gpu", data)
                runner.main()
                self.assertEqual(modified, log.stat().st_mtime_ns)
            state = json.loads((root / "coordination/results/state.json").read_text())
            self.assertEqual(state["jobs"]["preflight_test"]["status"], "completed")
            self.assertEqual(state["jobs"]["preflight_test"]["returncode"], 0)

    def test_unknown_jobs_cannot_run_shell_commands(self):
        with self.assertRaises(ValueError):
            runner.command_for({"id": "bad", "type": "shell", "cmd": ["false"]}, Path("/tmp"))

    def test_failed_process_is_not_reported_as_successful(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "scripts").mkdir()
            (root / "scripts/inspect_environment.py").write_text("raise SystemExit(7)\n")
            (root / "coordination").mkdir()
            (root / "coordination/jobs.json").write_text(json.dumps({
                "jobs": [{"id": "failed_test", "type": "preflight", "timeout_seconds": 30}]}))
            with patch.object(runner, "ROOT", root), patch.object(sys, "argv", ["runner", "--once", "--no-sync"]):
                runner.main()
            status = json.loads((root / "coordination/results/state.json").read_text())["jobs"]["failed_test"]
            self.assertEqual(status["status"], "failed")
            self.assertEqual(status["returncode"], 7)


if __name__ == "__main__":
    unittest.main()
