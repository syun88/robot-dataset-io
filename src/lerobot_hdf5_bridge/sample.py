from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import h5py
import numpy as np

from .bridge import SCHEMA_VERSION


def create_sample_hdf5(path: Path, *, overwrite: bool = False) -> Path:
    if path.exists():
        if not overwrite:
            raise FileExistsError(path)
        path.unlink()
    path.parent.mkdir(parents=True, exist_ok=True)

    features = {
        "observation.state": {"dtype": "float32", "shape": [2], "names": ["x", "y"]},
        "action": {"dtype": "float32", "shape": [2], "names": ["dx", "dy"]},
        "observation.images.front": {
            "dtype": "image",
            "shape": [32, 32, 3],
            "names": ["height", "width", "channels"],
        },
    }
    with h5py.File(path, "w") as h5:
        h5.attrs["schema_version"] = SCHEMA_VERSION
        h5.attrs["created_by"] = "lerobot-hdf5-bridge"
        h5.attrs["created_at"] = datetime.now(UTC).isoformat()
        h5.attrs["fps"] = 10
        h5.attrs["visual_frames_included"] = True
        metadata = h5.create_group("metadata")
        string_dtype = h5py.string_dtype(encoding="utf-8")
        metadata.create_dataset("features_json", data=json.dumps(features), dtype=string_dtype)
        metadata.create_dataset("tasks_json", data=json.dumps({0: "move the dot"}), dtype=string_dtype)
        metadata.create_dataset("info_json", data=json.dumps({"features": features, "fps": 10}), dtype=string_dtype)

        episodes = h5.create_group("episodes")
        for episode_index in range(2):
            episode = episodes.create_group(f"{episode_index:06d}")
            episode.attrs["episode_index"] = episode_index
            episode.attrs["length"] = 4
            feature_group = episode.create_group("features")
            states = np.asarray([[i, episode_index] for i in range(4)], dtype=np.float32)
            actions = np.asarray([[0.1 * i, -0.1 * i] for i in range(4)], dtype=np.float32)
            images = np.zeros((4, 32, 32, 3), dtype=np.uint8)
            for frame in range(4):
                images[frame, :, :, 0] = frame * 50
                images[frame, :, :, 1] = episode_index * 80
                images[frame, 8:24, 8:24, 2] = 255
            feature_group.create_dataset("observation.state", data=states, compression="gzip")
            feature_group.create_dataset("action", data=actions, compression="gzip")
            image_dataset = feature_group.create_dataset(
                "observation.images.front", data=images, compression="gzip"
            )
            image_dataset.attrs["storage_layout"] = "HWC"
            episode.create_dataset(
                "tasks",
                data=np.asarray(["move the dot"] * 4, dtype=object),
                dtype=string_dtype,
            )
    return path
