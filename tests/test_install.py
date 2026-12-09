"""Exercise a real downstream dependency install, offline and outside the checkout."""

import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import venv
from pathlib import Path


class InstallationTest(unittest.TestCase):
    @unittest.skipUnless(all(importlib.util.find_spec(m) for m in ("pip", "setuptools", "wheel")),
                         "offline wheel check requires pip, setuptools and wheel")
    def test_downstream_wheel_import(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            source, consumer = work / "library", work / "consumer"
            source.mkdir()
            consumer.mkdir()
            for file in ("pyproject.toml", "README.md", "LICENSE"):
                shutil.copy(root / file, source)
            shutil.copytree(root / "threadtrail", source / "threadtrail", ignore=shutil.ignore_patterns("__pycache__"))
            (consumer / "pyproject.toml").write_text(
                '[build-system]\nrequires=["setuptools"]\nbuild-backend="setuptools.build_meta"\n'
                '[project]\nname="trail-consumer"\nversion="1"\ndependencies=["threadtrail==0.1.0"]\n'
                '[tool.setuptools]\npy-modules=["consumer"]\n')
            (consumer / "consumer.py").write_text(
                'import asyncio\nfrom threadtrail import Tracker, SourceRecord, ClaimDraft\n'
                'async def main():\n'
                '    with Tracker() as t:\n'
                '        r = SourceRecord("mail", "one", "1", "2025-01-01", "Ready")\n'
                '        await t.ingest(r, claims=[ClaimDraft("Release", "Ready", "Ready")])\n'
                '        assert t.search("Ready")[0].evidence[0].quote == "Ready"\n'
                'asyncio.run(main())\n')
            env = dict(os.environ, PIP_NO_INDEX="1", PIP_DISABLE_PIP_VERSION_CHECK="1")
            env.pop("PYTHONPATH", None)

            def run(*cmd):
                p = subprocess.run(cmd, cwd=work, env=env, capture_output=True, text=True)
                self.assertEqual(p.returncode, 0, p.stdout + p.stderr)

            pip = [sys.executable, "-m", "pip"]
            run(*pip, "wheel", "--no-build-isolation", "--no-deps", "-w", str(work), str(source), str(consumer))
            venv.EnvBuilder(with_pip=False).create(work / "env")
            python = str(work / "env" / ("Scripts/python.exe" if os.name == "nt" else "bin/python"))
            run(*pip, "--python", python, "install", "--find-links", str(work), "trail-consumer")
            run(python, "-I", "-m", "consumer")
            run(python, "-I", "-m", "threadtrail.benchmark")
