#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Kernel environment scripts must parse arguments before probing the host."""

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "devops" / "kernel-dev" / "scripts"


@unittest.skipUnless(shutil.which("bash"), "bash required")
class KernelEnvironmentCli(unittest.TestCase):
    def test_arguments_before_detection(self):
        with tempfile.TemporaryDirectory() as tmp:
            marker = Path(tmp) / "called"
            uname = Path(tmp) / "uname"
            uname.write_text('#!/bin/sh\n: > "$MARKER"\nexit 77\n', encoding="utf-8")
            uname.chmod(0o755)
            for script in ("setup.sh", "check-env.sh"):
                for args, status in (
                    (["-h"], 0),
                    (["--help"], 0),
                    (["--install"], 2),
                    (["extra"], 2),
                    (["-h", "extra"], 2),
                ):
                    with self.subTest(script=script, args=args):
                        proc = subprocess.run(
                            [shutil.which("bash"), str(SCRIPTS / script), *args],
                            env={**os.environ, "PATH": tmp, "MARKER": str(marker)},
                            capture_output=True,
                            text=True,
                            timeout=5,
                        )
                        self.assertFalse(marker.exists())
                        self.assertEqual(proc.returncode, status)
                        self.assertIn(f"Usage: ./{script}", proc.stderr if status else proc.stdout)
                        self.assertEqual(proc.stdout if status else proc.stderr, "")


if __name__ == "__main__":
    unittest.main()
