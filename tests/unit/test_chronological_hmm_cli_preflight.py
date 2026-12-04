"""The research CLI must reject .env before importing any application package."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


CLI = Path(__file__).resolve().parents[2] / "scripts" / "evaluate_frozen_hmm_chronology.py"


def copied_cli(tmp_path: Path) -> tuple[Path, Path]:
    root = tmp_path / "research"
    script = root / "scripts" / CLI.name
    script.parent.mkdir(parents=True)
    script.write_bytes(CLI.read_bytes())
    package = root / "src" / "neutralgrid"
    validation = package / "validation"
    validation.mkdir(parents=True)
    (package / "__init__.py").write_text(
        "from pathlib import Path\n"
        "root=Path(__file__).resolve().parents[2]\n"
        "(root/'package_imported').write_text('yes')\n"
        "from dotenv import load_dotenv\n"
        "load_dotenv(root/'.env')\n", encoding="utf-8")
    (root / "src" / "dotenv.py").write_text(
        "from pathlib import Path\n"
        "def load_dotenv(path):\n"
        "    (Path(path).parent/'dotenv_called').write_text('yes')\n"
        "    if Path(path).is_file(): Path(path).read_text()\n", encoding="utf-8")
    (validation / "__init__.py").write_text("", encoding="utf-8")
    (validation / "chronological_hmm.py").write_text(
        "from pathlib import Path\n"
        "def run_manifest(manifest,output):\n"
        "    (Path(manifest).parent/'runner_called').write_text('yes')\n"
        "    return dict(status='sentinel',artifact_version='synthetic',forecast_pairs=0,evaluated_symbols=0,utc_days=0)\n",
        encoding="utf-8")
    return root, script


def safe_child_environment() -> dict[str, str]:
    # Do not copy or inspect inherited account environment values.
    env = {key: os.environ[key] for key in ("SYSTEMROOT", "WINDIR", "PATH", "TEMP", "TMP") if key in os.environ}
    env.update(BINANCE_API_KEY="", BINANCE_API_SECRET="", PYTHONDONTWRITEBYTECODE="1")
    return env


def invoke(root: Path, script: Path, *, lstat_result: str | None = None) -> subprocess.CompletedProcess[str]:
    args = [str(script), "--manifest", str(root / "manifest.json"), "--output", str(root / "output")]
    if lstat_result is None:
        command = [sys.executable, "-I", *args]
    else:
        # A fresh child simulates OS metadata errors or dangling-symlink lstat
        # results without requiring Windows symlink-creation privileges.
        code = (
            "import pathlib,runpy,sys,types\n"
            f"target=pathlib.Path({str(root / '.env')!r})\n"
            "original=pathlib.Path.lstat\n"
            "def guarded(self,*a,**kw):\n"
            "    if self==target:\n"
            + ("        raise PermissionError('synthetic metadata denial')\n" if lstat_result == "permission" else
               "        return types.SimpleNamespace(st_mode=0o120777)\n")
            + "    return original(self,*a,**kw)\n"
            "pathlib.Path.lstat=guarded\n"
            f"sys.argv={args!r}\n"
            f"runpy.run_path({str(script)!r},run_name='__main__')\n"
        )
        command = [sys.executable, "-I", "-c", code]
    return subprocess.run(command, cwd=root, env=safe_child_environment(), capture_output=True, text=True,
                          timeout=30, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


@pytest.mark.parametrize("entry_kind", ["file", "directory"])
def test_existing_env_rejected_before_any_package_import_or_dotenv_read(tmp_path: Path, entry_kind: str) -> None:
    root, script = copied_cli(tmp_path)
    if entry_kind == "file":
        (root / ".env").write_text("HARMLESS_SENTINEL=must_not_be_read\n", encoding="utf-8")
    else:
        (root / ".env").mkdir()
    result = invoke(root, script)
    assert result.returncode == 2, result.stdout + result.stderr
    assert ".env" in result.stdout
    assert "must_not_be_read" not in result.stdout + result.stderr
    assert not (root / "package_imported").exists()
    assert not (root / "dotenv_called").exists()
    assert not (root / "runner_called").exists()
    assert (root / ".env").exists()


@pytest.mark.parametrize("condition", ["permission", "symlink"])
def test_lstat_error_or_symlink_entry_fails_closed_without_import(tmp_path: Path, condition: str) -> None:
    root, script = copied_cli(tmp_path)
    result = invoke(root, script, lstat_result=condition)
    assert result.returncode == 2, result.stdout + result.stderr
    assert ".env" in result.stdout
    assert not (root / "package_imported").exists()
    assert not (root / "dotenv_called").exists()
    assert not (root / "runner_called").exists()


def test_clean_research_root_imports_and_calls_runner(tmp_path: Path) -> None:
    root, script = copied_cli(tmp_path)
    result = invoke(root, script)
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(result.stdout)["status"] == "sentinel"
    assert (root / "package_imported").is_file()
    assert (root / "runner_called").is_file()


def test_help_does_not_import_application_package(tmp_path: Path) -> None:
    root, script = copied_cli(tmp_path)
    (root / ".env").write_text("HARMLESS_SENTINEL=not_needed_for_help\n", encoding="utf-8")
    result = subprocess.run([sys.executable, "-I", str(script), "--help"], cwd=root,
                            env=safe_child_environment(),
                            capture_output=True, text=True, timeout=30,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    assert result.returncode == 0
    assert not (root / "package_imported").exists()
    assert not (root / "dotenv_called").exists()
