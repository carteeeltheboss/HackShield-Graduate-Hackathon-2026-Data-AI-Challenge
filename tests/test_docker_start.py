import hashlib
import io
from unittest.mock import Mock

import pytest

from vericlaim import docker_start


def test_replaces_corrupt_checkpoint_and_reuses_verified_cache(tmp_path, monkeypatch):
    path = tmp_path / "deployed.pt"
    path.write_bytes(b"damaged")
    content = b"checkpoint bytes"
    monkeypatch.setattr(docker_start, "MODEL_SHA256", hashlib.sha256(content).hexdigest())
    download = Mock(return_value=io.BytesIO(content))
    monkeypatch.setattr(docker_start, "urlopen", download)

    docker_start.ensure_checkpoint(path)
    docker_start.ensure_checkpoint(path)

    assert path.read_bytes() == content
    download.assert_called_once()
    assert list(tmp_path.iterdir()) == [path]


def test_rejects_checkpoint_with_unexpected_checksum(tmp_path, monkeypatch):
    path = tmp_path / "deployed.pt"
    monkeypatch.setattr(docker_start, "urlopen", lambda *_args, **_kwargs: io.BytesIO(b"unexpected"))

    with pytest.raises(ValueError, match="failed SHA-256 verification"):
        docker_start.ensure_checkpoint(path)

    assert not list(tmp_path.iterdir())


def test_startup_exits_when_inference_fails(tmp_path, monkeypatch, caplog):
    path = tmp_path / "deployed.pt"
    path.write_bytes(b"verified fixture")
    monkeypatch.setattr(docker_start, "MODEL_SHA256", docker_start.file_sha256(path))
    monkeypatch.setenv("VERICLAIM_VISION_MODEL", str(path))
    monkeypatch.setattr(docker_start, "analyze_image", Mock(side_effect=RuntimeError("inference failed")))

    assert docker_start.main() == 1
    assert "Streamlit will not start" in caplog.text
