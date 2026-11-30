import json
import re
import subprocess
from pathlib import Path

import pytest

from investiq.backtest.registry import data_hash, new_run

REPO = Path(__file__).resolve().parent.parent


def write(folder: Path, name: str, payload: bytes) -> Path:
    path = folder / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return path


def files_in(folder: Path) -> list[Path]:
    return sorted(folder.rglob("*.parquet"))


def test_same_bytes_give_the_same_hash_even_in_another_folder(tmp_path):
    for root in (tmp_path / "one", tmp_path / "two"):
        write(root, "processed/1D/close.parquet", b"alpha")
        write(root, "processed/1D/open.parquet", b"beta")
    one, two = tmp_path / "one", tmp_path / "two"
    assert data_hash(files_in(one), one) == data_hash(files_in(two), two)


def test_hash_does_not_depend_on_the_order_files_are_given(tmp_path):
    write(tmp_path, "a.parquet", b"1")
    write(tmp_path, "b.parquet", b"2")
    files = files_in(tmp_path)
    assert data_hash(files, tmp_path) == data_hash(files[::-1], tmp_path)


def test_one_changed_byte_changes_the_hash(tmp_path):
    path = write(tmp_path, "close.parquet", b"alpha")
    before = data_hash([path], tmp_path)
    path.write_bytes(b"alphb")
    assert data_hash([path], tmp_path) != before


def test_a_renamed_file_changes_the_hash(tmp_path):
    a = write(tmp_path, "a.parquet", b"same")
    before = data_hash([a], tmp_path)
    b = a.rename(tmp_path / "b.parquet")
    assert data_hash([b], tmp_path) != before


def test_new_run_writes_config_with_git_sha_dirty_flag_and_data_hash(tmp_path):
    write(tmp_path / "data", "processed/1D/close.parquet", b"alpha")
    run = new_run("backtest", {"timeframe": "1D", "cash": 10_000}, tmp_path / "data", root=tmp_path / "reports")
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True, timeout=30)
    sha = head.stdout.strip()
    saved = json.loads((run.path / "config.json").read_text())
    assert saved["git_sha"] == sha
    assert isinstance(saved["git_dirty"], bool)
    assert saved["data_hash"] == data_hash(files_in(tmp_path / "data"), tmp_path / "data")
    assert saved["config"] == {"timeframe": "1D", "cash": 10_000}
    assert saved["kind"] == "backtest"
    assert re.fullmatch(rf"\d{{8}}T\d{{6}}Z-{sha[:7]}-backtest", run.path.name)
    assert run.path.parent == tmp_path / "reports"


def test_two_runs_in_the_same_second_get_different_folders(tmp_path):
    runs = {new_run("x", {}, tmp_path, root=tmp_path / "reports").path for _ in range(3)}
    assert len(runs) == 3


def test_data_files_argument_limits_what_is_hashed(tmp_path):
    keep = write(tmp_path, "processed/1D/close.parquet", b"a")
    write(tmp_path, "processed/1H/close.parquet", b"b")
    run = new_run("x", {}, tmp_path, root=tmp_path / "reports", data_files=[keep])
    assert run.config["data_files"] == ["processed/1D/close.parquet"]
    assert run.config["data_hash"] == data_hash([keep], tmp_path)


def test_reports_folder_is_gitignored():
    done = subprocess.run(["git", "check-ignore", "reports/x"], cwd=REPO, capture_output=True, timeout=30)
    assert done.returncode == 0


@pytest.mark.parametrize("kind", ["backtest", "walkforward"])
def test_kind_is_part_of_the_folder_name(tmp_path, kind):
    assert new_run(kind, {}, tmp_path, root=tmp_path / "r").path.name.endswith(f"-{kind}")
