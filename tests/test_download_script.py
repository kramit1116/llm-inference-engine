import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "dl", Path(__file__).parent.parent / "scripts/download_weights.py"
)
dl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dl)


def test_sha256_and_verify_detect_changes(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "model.safetensors").write_bytes(b"abc")
    sums = tmp_path / "m.sha256"
    lines = [f"{dl.sha256_of(tmp_path / n)}  {n}" for n in ("config.json", "model.safetensors")]
    sums.write_text("\n".join(lines) + "\n")
    assert dl.verify(tmp_path, sums) == []
    (tmp_path / "model.safetensors").write_bytes(b"abd")
    bad = dl.verify(tmp_path, sums)
    assert len(bad) == 1 and "model.safetensors" in bad[0]
    (tmp_path / "config.json").unlink()
    assert any("missing" in b for b in dl.verify(tmp_path, sums))


def test_known_models_and_known_digest(tmp_path):
    assert set(dl.MODELS) == {"smollm2-360m-instruct", "smollm2-135m-instruct"}
    (tmp_path / "x").write_bytes(b"")
    assert dl.sha256_of(tmp_path / "x") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
