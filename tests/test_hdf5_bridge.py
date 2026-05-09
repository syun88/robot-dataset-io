from __future__ import annotations

from pathlib import Path

from lerobot_hdf5_bridge.bridge import inspect_hdf5, parse_source
from lerobot_hdf5_bridge.sample import create_sample_hdf5


def test_parse_huggingface_dataset_url() -> None:
    spec = parse_source("https://huggingface.co/datasets/lerobot/pusht")
    assert spec.kind == "lerobot-hub"
    assert spec.repo_id == "lerobot/pusht"


def test_sample_hdf5_inspection(tmp_path: Path) -> None:
    path = create_sample_hdf5(tmp_path / "sample.hdf5")
    summary = inspect_hdf5(path)
    assert summary["format"] == "hdf5"
    assert summary["episodes"] == 2
    assert summary["frames"] == 8
    assert "observation.state" in summary["features"]
    assert len(summary["preview_rows"]) == 2
    assert summary["preview_rows"][0]["episode_index"] == 0
    assert summary["preview_rows"][0]["length"] == 4
    assert summary["preview_video"] is None


def test_sample_hdf5_video_preview(tmp_path: Path) -> None:
    path = create_sample_hdf5(tmp_path / "sample.hdf5")
    summary = inspect_hdf5(path, include_preview_video=True)
    assert summary["preview_video"] is not None
    assert Path(summary["preview_video"]).exists()
