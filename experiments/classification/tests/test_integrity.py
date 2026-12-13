"""§12/§13 integrity: input hashes, repository snapshots, never-overwrite run directories."""
import shutil

import pytest

from .. import config as C
from .. import data, manifest


def test_real_inputs_match_protocol_hashes():
    got = data.verify_inputs()
    assert set(got) == {v[0] for v in C.INPUTS.values()}


def test_tampered_input_is_rejected(tmp_path):
    for _, (rel, _) in C.INPUTS.items():
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(C.ROOT / rel, dst)
    data.verify_inputs(tmp_path)                          # identical copies pass
    p = tmp_path / C.INPUTS["topic_counts"][0]
    p.write_bytes(p.read_bytes() + b"\n")
    with pytest.raises(data.IntegrityError):
        data.verify_inputs(tmp_path)


def test_snapshot_detects_added_changed_removed(tmp_path):
    (tmp_path / "a.txt").write_text("1")
    (tmp_path / "b.txt").write_text("2")
    (tmp_path / "out").mkdir()
    before = manifest.snapshot(tmp_path, exclude=tmp_path / "out")
    (tmp_path / "a.txt").write_text("changed")
    (tmp_path / "b.txt").unlink()
    (tmp_path / "c.txt").write_text("new")
    (tmp_path / "out" / "result.csv").write_text("allowed")   # inside the run dir: ignored
    d = manifest.diff_snapshots(before, manifest.snapshot(tmp_path, exclude=tmp_path / "out"))
    assert d == {"added": ["c.txt"], "removed": ["b.txt"], "changed": ["a.txt"]}


def test_repository_snapshot_covers_protected_files():
    snap = manifest.snapshot(C.ROOT, exclude=C.OUTPUT_ROOT)
    for rel in ("app.py", "run_pipeline.py", "config.py", "src/modeling.py",
                "results/tables/model_results.csv", "data/raw/collection_log_independent.json",
                "experiments/classification/PROTOCOL.md"):
        assert rel in snap, rel
    assert not any(k.startswith((".git/", ".venv/")) for k in snap)


def test_run_directory_is_never_reused(tmp_path):
    first = manifest.new_run_dir(tmp_path)
    assert first.exists()
    with pytest.raises(FileExistsError):
        first.mkdir(parents=True, exist_ok=False)
    for p in tmp_path.iterdir():
        assert p.name.startswith("run_")


def test_manifest_records_versions_seeds_and_protocol():
    info = manifest.protocol_info()
    assert info["protocol_version"] == "v3" and len(info["protocol_sha256"]) == 64
    env = manifest.environment()
    assert env["packages"]["scikit-learn"] and env["packages"]["numpy"]
    s = manifest.seeds()
    assert s["topic_bootstrap"] == {"seed": 42, "B": 10_000} and s["models"] == 42
