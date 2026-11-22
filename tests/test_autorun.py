import importlib.util
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("autorun", ROOT / "cy632_autorunner/autorun.py")
autorun = importlib.util.module_from_spec(spec)
spec.loader.exec_module(autorun)


class AutorunnerTests(unittest.TestCase):
    def test_idle_hash_and_environment(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / autorun.FOLDER).mkdir()
            job = root / autorun.FOLDER / "job.sh"
            job.write_text("\n # IDLE waiting\necho should-not-run\n")
            content, digest, idle = autorun.job_content(root)
            self.assertTrue(idle)
            self.assertEqual(len(digest), 64)
            (root / ".venv/bin").mkdir(parents=True)
            (root / ".env").write_text("export CY632_TEST='value with spaces' # comment\n")
            env = autorun.load_env(root)
            self.assertEqual(env["CY632_TEST"], "value with spaces")
            self.assertEqual(env["PYTHONUNBUFFERED"], "1")
            self.assertEqual(env["PATH"].split(os.pathsep)[0], str((root / ".venv/bin").resolve()))
            (root / ".env").write_text("$(touch malicious)\n")
            with self.assertRaises(ValueError):
                autorun.load_env(root)

    def test_nonzero_exit_and_last_400_lines(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / autorun.FOLDER).mkdir()
            content = b"#!/bin/bash\nfor i in {1..450}; do echo line-$i; done\nexit 7\n"
            with patch.object(autorun, "gpu_info", return_value={"available": False}):
                state = autorun.run_job(root, content, "b" * 64, "cy632/autorunner", sync=False, interval=.01)
            self.assertEqual(state["status"], "failed")
            self.assertEqual(state["exit_code"], 7)
            latest = (root / autorun.FOLDER / "status/latest.log").read_text().splitlines()
            self.assertEqual(len(latest), 400)
            self.assertEqual(latest[-1], "line-450")

    def test_git_round_trip_preserves_main_and_does_not_rerun(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            root, remote = directory / "work", directory / "remote.git"
            root.mkdir()
            def command(*args, cwd=root):
                return subprocess.check_output(["git", *args], cwd=cwd, stderr=subprocess.PIPE, text=True).strip()
            command("init", "--bare", str(remote))
            command("init", "-b", "main")
            command("config", "user.name", "Test")
            command("config", "user.email", "test@localhost")
            (root / ".gitignore").write_text("logs/\n.env\nresults/\n")
            (root / "seed.txt").write_text("main unchanged\n")
            command("add", ".")
            command("commit", "-m", "Seed main")
            main_sha = command("rev-parse", "main")
            command("switch", "-c", "cy632/autorunner")
            (root / autorun.FOLDER).mkdir()
            (root / autorun.FOLDER / "job.sh").write_text("# IDLE\n")
            command("add", ".")
            command("commit", "-m", "Add idle job")
            command("remote", "add", "origin", str(remote))
            command("push", "origin", "main", "cy632/autorunner")
            with patch.object(autorun, "gpu_info", return_value={"available": False}):
                autorun.watch(root, False)
                self.assertEqual(json.loads((root / autorun.FOLDER / "status/state.json").read_text())["status"], "idle")
                # Simulate a new local job arriving from a separate machine.
                client = directory / "client"
                command("clone", "--branch", "cy632/autorunner", str(remote), str(client), cwd=directory)
                command("config", "user.name", "Client", cwd=client)
                command("config", "user.email", "client@localhost", cwd=client)
                (client / autorun.FOLDER / "job.sh").write_text(
                    '#!/bin/bash\nset -euo pipefail\necho stdout-ready\necho stderr-ready >&2\n'
                    'echo once >> executed.txt\nmkdir -p results\nprintf \'{"accuracy": 0.5}\\n\' > results/metrics.json\n')
                command("add", ".", cwd=client)
                command("commit", "-m", "Submit test job", cwd=client)
                command("push", "origin", "cy632/autorunner", cwd=client)
                autorun.watch(root, False)
                state = json.loads((root / autorun.FOLDER / "status/state.json").read_text())
                self.assertEqual(state["status"], "done")
                self.assertEqual(state["exit_code"], 0)
                self.assertTrue((root / autorun.FOLDER / "status/artifacts/results/metrics.json").exists())
                self.assertIn("stderr-ready", (root / autorun.FOLDER / "status/latest.log").read_text())
                autorun.watch(root, False)
                self.assertEqual((root / "executed.txt").read_text(), "once\n")
            self.assertEqual(command("rev-parse", "main"), main_sha)
            self.assertEqual(command("rev-parse", "refs/heads/main", cwd=remote), main_sha)
            command("pull", "--rebase", "--autostash", cwd=client)
            self.assertEqual(json.loads((client / autorun.FOLDER / "status/state.json").read_text())["status"], "done")

    def test_refuses_main(self):
        with patch.object(autorun, "git", return_value="main"):
            with self.assertRaises(RuntimeError):
                autorun.branch_name(ROOT)

    def test_running_updates_are_published_before_completion(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / autorun.FOLDER).mkdir()
            seen = []
            actual_publish = autorun.publish
            def recording_publish(root, state, log, branch, sync):
                actual_publish(root, state, log, branch, sync=False)
                seen.append(state["status"])
            with patch.object(autorun, "gpu_info", return_value={"available": False}), \
                 patch.object(autorun, "publish", side_effect=recording_publish):
                autorun.run_job(root, b"echo started\nsleep 0.6\necho finished\n", "c" * 64,
                                "cy632/autorunner", sync=False, interval=.1)
            self.assertGreaterEqual(seen.count("running"), 2)
            self.assertEqual(seen[-1], "done")


if __name__ == "__main__":
    unittest.main()
