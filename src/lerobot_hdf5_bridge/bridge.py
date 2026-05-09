from __future__ import annotations

import json
import math
import os
import shutil
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import h5py
import numpy as np
from huggingface_hub import HfApi
from PIL import Image


SCHEMA_VERSION = "1.0"
DEFAULT_FEATURE_KEYS = {"timestamp", "frame_index", "episode_index", "index", "task_index"}
VISUAL_DTYPES = {"image", "video"}


@dataclass(frozen=True)
class ConversionResult:
    output_path: str
    output_format: str
    summary: dict[str, Any]
    uploaded_repo: str | None = None


@dataclass(frozen=True)
class SourceSpec:
    kind: str
    source: str
    repo_id: str | None = None
    root: Path | None = None


def parse_source(source: str, repo_id: str | None = None) -> SourceSpec:
    source = source.strip()
    expanded = Path(os.path.expanduser(source))
    if expanded.exists():
        if expanded.is_file() and expanded.suffix.lower() in {".h5", ".hdf5"}:
            return SourceSpec(kind="hdf5", source=str(expanded), root=expanded)
        if (expanded / "meta" / "info.json").exists():
            return SourceSpec(
                kind="lerobot-local",
                source=str(expanded),
                repo_id=repo_id or _infer_local_repo_id(expanded),
                root=expanded,
            )
        return SourceSpec(kind="local-path", source=str(expanded), root=expanded)

    parsed = urlparse(source)
    if parsed.scheme in {"http", "https"} and parsed.netloc.endswith("huggingface.co"):
        parts = [part for part in parsed.path.split("/") if part]
        if len(parts) >= 3 and parts[0] == "datasets":
            return SourceSpec(kind="lerobot-hub", source=source, repo_id="/".join(parts[1:3]))
        if len(parts) >= 2:
            return SourceSpec(kind="lerobot-hub", source=source, repo_id="/".join(parts[:2]))

    if source.startswith("hf://datasets/"):
        return SourceSpec(kind="lerobot-hub", source=source, repo_id=source.removeprefix("hf://datasets/"))

    if "/" in source and not source.startswith(("/", "./", "../")):
        return SourceSpec(kind="lerobot-hub", source=source, repo_id=source)

    return SourceSpec(kind="unknown", source=source, repo_id=repo_id)


def to_hdf5(
    source: str,
    output_path: str | Path,
    *,
    repo_id: str | None = None,
    episodes: list[int] | None = None,
    include_visual: bool = True,
    overwrite: bool = False,
    push_to_hub: bool = False,
    hub_repo_id: str | None = None,
    private: bool = False,
    max_preview_frames: int = 6,
) -> ConversionResult:
    dataset = _load_lerobot_dataset(source, repo_id=repo_id, download_videos=include_visual)
    output = Path(output_path).expanduser()
    _prepare_file_output(output, overwrite=overwrite)
    output.parent.mkdir(parents=True, exist_ok=True)

    source_spec = parse_source(source, repo_id=repo_id)
    feature_schema = _json_ready(dataset.features)
    export_features = {
        key: value
        for key, value in feature_schema.items()
        if include_visual or value.get("dtype") not in VISUAL_DTYPES
    }
    task_map = _task_map(dataset)
    episode_indices = episodes if episodes is not None else list(range(int(dataset.num_episodes)))

    with h5py.File(output, "w") as h5:
        h5.attrs["schema_version"] = SCHEMA_VERSION
        h5.attrs["created_by"] = "lerobot-hdf5-bridge"
        h5.attrs["created_at"] = datetime.now(UTC).isoformat()
        h5.attrs["source"] = source
        h5.attrs["source_kind"] = source_spec.kind
        h5.attrs["visual_frames_included"] = bool(include_visual)
        h5.attrs["fps"] = int(dataset.fps)

        metadata = h5.create_group("metadata")
        _write_json_dataset(metadata, "info_json", _json_ready(dataset.meta.info))
        _write_json_dataset(metadata, "features_json", export_features)
        _write_json_dataset(metadata, "tasks_json", task_map)

        episodes_group = h5.create_group("episodes")
        for episode_index in episode_indices:
            _write_lerobot_episode_to_hdf5(
                dataset=dataset,
                episodes_group=episodes_group,
                episode_index=int(episode_index),
                features=export_features,
                task_map=task_map,
                include_visual=include_visual,
            )

    uploaded_repo = None
    if push_to_hub:
        if not hub_repo_id:
            raise ValueError("HDF5 を Hugging Face にアップロードするには hub_repo_id が必要です。")
        uploaded_repo = upload_file_to_hub(output, hub_repo_id, private=private)

    summary = inspect_hdf5(output, max_preview_frames=max_preview_frames)
    return ConversionResult(str(output), "hdf5", summary, uploaded_repo)


def from_hdf5_to_lerobot(
    source: str | Path,
    output_dir: str | Path,
    *,
    repo_id: str,
    visual_storage: str = "image",
    overwrite: bool = False,
    push_to_hub: bool = False,
    private: bool = False,
    fps: int | None = None,
    robot_type: str | None = None,
    max_preview_frames: int = 6,
) -> ConversionResult:
    source_path = Path(source).expanduser()
    if not source_path.exists():
        raise FileNotFoundError(source_path)
    output = Path(output_dir).expanduser()
    _prepare_directory_output(output, overwrite=overwrite)

    LeRobotDataset = _lerobot_dataset_cls()
    with h5py.File(source_path, "r") as h5:
        features = _read_json_dataset(h5["metadata"], "features_json")
        features = _features_for_lerobot_create(features, visual_storage=visual_storage)
        dataset_fps = int(fps or h5.attrs.get("fps", 30))
        dataset = LeRobotDataset.create(
            repo_id=repo_id,
            fps=dataset_fps,
            features=features,
            root=output,
            robot_type=robot_type,
            use_videos=visual_storage == "video",
        )

        for episode_name in _sorted_episode_names(h5):
            episode_group = h5["episodes"][episode_name]
            _append_hdf5_episode_to_lerobot(dataset, episode_group, features)

        dataset.finalize()
        if push_to_hub:
            dataset.push_to_hub(private=private)

    summary = inspect_lerobot(str(output), repo_id=repo_id, max_preview_frames=max_preview_frames)
    return ConversionResult(str(output), "lerobot", summary, repo_id if push_to_hub else None)


def inspect_source(
    source: str,
    *,
    repo_id: str | None = None,
    max_preview_frames: int = 6,
    include_preview_video: bool = False,
) -> dict[str, Any]:
    spec = parse_source(source, repo_id=repo_id)
    if spec.kind == "hdf5":
        return inspect_hdf5(
            Path(spec.source),
            max_preview_frames=max_preview_frames,
            include_preview_video=include_preview_video,
        )
    if spec.kind in {"lerobot-local", "lerobot-hub"}:
        return inspect_lerobot(
            source,
            repo_id=repo_id,
            max_preview_frames=max_preview_frames,
            include_preview_video=include_preview_video,
        )
    raise ValueError(f"入力形式を判定できません: {source}")


def inspect_hdf5(
    path: str | Path,
    *,
    max_preview_frames: int = 6,
    include_preview_video: bool = False,
) -> dict[str, Any]:
    path = Path(path).expanduser()
    with h5py.File(path, "r") as h5:
        features = _read_json_dataset(h5["metadata"], "features_json")
        episode_names = _sorted_episode_names(h5)
        lengths = [int(h5["episodes"][name].attrs["length"]) for name in episode_names]
        preview = [
            _preview_hdf5_episode(h5["episodes"][name], features)
            for name in episode_names[:max_preview_frames]
        ]
        video_preview = None
        if episode_names:
            episode_group = h5["episodes"][episode_names[0]]
            if include_preview_video:
                video_preview = _preview_hdf5_episode_video(
                    episode_group,
                    features,
                    fps=int(h5.attrs.get("fps", 30)),
                )

        return {
            "format": "hdf5",
            "path": str(path),
            "schema_version": h5.attrs.get("schema_version", ""),
            "fps": int(h5.attrs.get("fps", 0)),
            "episodes": len(episode_names),
            "frames": sum(lengths),
            "features": list(features),
            "visual_features": [key for key, ft in features.items() if ft.get("dtype") in VISUAL_DTYPES],
            "visual_frames_included": bool(h5.attrs.get("visual_frames_included", False)),
            "preview_rows": preview,
            "preview_video": video_preview,
        }


def inspect_lerobot(
    source: str,
    *,
    repo_id: str | None = None,
    max_preview_frames: int = 6,
    include_preview_video: bool = False,
) -> dict[str, Any]:
    dataset = _load_lerobot_dataset(source, repo_id=repo_id, download_videos=True)
    features = _json_ready(dataset.features)
    task_map = _task_map(dataset)
    preview = []
    video_preview = None
    first_episode_info = None
    total = min(max_preview_frames, int(dataset.num_episodes))
    for episode_index in range(total):
        episode_info = _episode_info(dataset, episode_index)
        if first_episode_info is None:
            first_episode_info = episode_info
        start = int(episode_info.get("dataset_from_index", 0))
        end = int(episode_info.get("dataset_to_index", start + episode_info.get("length", 0)))
        first_row = dataset[start] if end > start else {}
        preview.append(_preview_lerobot_episode(episode_info, first_row, features, task_map))

    if include_preview_video and first_episode_info is not None:
        video_preview = _preview_lerobot_episode_video(dataset, first_episode_info, features)

    return {
        "format": "lerobot",
        "path": str(getattr(dataset, "root", "")),
        "repo_id": getattr(dataset, "repo_id", repo_id or ""),
        "fps": int(dataset.fps),
        "episodes": int(dataset.num_episodes),
        "frames": int(dataset.num_frames),
        "features": list(features),
        "visual_features": [key for key, ft in features.items() if ft.get("dtype") in VISUAL_DTYPES],
        "preview_rows": preview,
        "preview_video": video_preview,
    }


def upload_file_to_hub(path: str | Path, repo_id: str, *, private: bool = False) -> str:
    path = Path(path)
    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True)
    api.upload_file(
        repo_id=repo_id,
        repo_type="dataset",
        path_or_fileobj=str(path),
        path_in_repo=path.name,
    )
    return repo_id


def _load_lerobot_dataset(source: str, *, repo_id: str | None, download_videos: bool):
    LeRobotDataset = _lerobot_dataset_cls()
    spec = parse_source(source, repo_id=repo_id)
    if spec.kind == "lerobot-local":
        return LeRobotDataset(spec.repo_id, root=spec.root, download_videos=download_videos)
    if spec.kind == "lerobot-hub":
        return LeRobotDataset(spec.repo_id, download_videos=download_videos)
    raise ValueError(f"LeRobotDataset として読み込めません: {source}")


def _lerobot_dataset_cls():
    try:
        from lerobot.datasets import LeRobotDataset
    except ImportError:
        try:
            from lerobot.datasets.lerobot_dataset import LeRobotDataset
        except Exception as exc:  # pragma: no cover - depends on optional runtime imports
            raise RuntimeError(
                "lerobot を import できません。`./install_app.sh` または `pip install -e .` を実行してください。"
            ) from exc
    except Exception as exc:  # pragma: no cover - depends on optional runtime imports
        raise RuntimeError(
            "lerobot を import できません。`./install_app.sh` または `pip install -e .` を実行してください。"
        ) from exc
    return LeRobotDataset


def _write_lerobot_episode_to_hdf5(
    *,
    dataset: Any,
    episodes_group: h5py.Group,
    episode_index: int,
    features: dict[str, dict[str, Any]],
    task_map: dict[int, str],
    include_visual: bool,
) -> None:
    episode_info = _episode_info(dataset, episode_index)
    start = int(episode_info.get("dataset_from_index", 0))
    end = int(episode_info.get("dataset_to_index", start + episode_info.get("length", 0)))
    episode_group = episodes_group.create_group(f"{episode_index:06d}")
    episode_group.attrs["episode_index"] = episode_index
    episode_group.attrs["length"] = end - start
    if "tasks" in episode_info:
        episode_group.attrs["tasks_json"] = json.dumps(_json_ready(episode_info["tasks"]), ensure_ascii=False)

    feature_group = episode_group.create_group("features")
    frame_tasks: list[str] = []
    values: dict[str, list[Any]] = {key: [] for key in features}

    for global_index in range(start, end):
        row = dataset[global_index] if include_visual else dataset.get_raw_item(global_index)
        frame_tasks.append(_task_for_row(row, task_map))
        for key, feature in features.items():
            if feature.get("dtype") in VISUAL_DTYPES and not include_visual:
                continue
            if key not in row:
                continue
            values[key].append(_normalize_feature_value(row[key], feature))

    for key, feature_values in values.items():
        if not feature_values:
            continue
        _write_feature_dataset(feature_group, key, feature_values, features[key])

    string_dtype = h5py.string_dtype(encoding="utf-8")
    episode_group.create_dataset("tasks", data=np.asarray(frame_tasks, dtype=object), dtype=string_dtype)


def _append_hdf5_episode_to_lerobot(dataset: Any, episode_group: h5py.Group, features: dict[str, dict]) -> None:
    feature_group = episode_group["features"]
    length = int(episode_group.attrs["length"])
    tasks = _read_episode_tasks(episode_group, length)
    for frame_index in range(length):
        frame: dict[str, Any] = {"task": tasks[frame_index]}
        for key, feature in features.items():
            if key in DEFAULT_FEATURE_KEYS:
                continue
            if key not in feature_group:
                raise ValueError(f"HDF5 episode {episode_group.name} に feature '{key}' がありません。")
            frame[key] = _read_feature_frame(feature_group[key], feature, frame_index)
        dataset.add_frame(frame)
    dataset.save_episode(parallel_encoding=False)


def _feature_dtype(feature: dict[str, Any]) -> str:
    return str(feature.get("dtype", "float32"))


def _normalize_feature_value(value: Any, feature: dict[str, Any]) -> Any:
    dtype = _feature_dtype(feature)
    if _is_torch_tensor(value):
        value = value.detach().cpu().numpy()
    if isinstance(value, Image.Image):
        value = np.asarray(value.convert("RGB"))
    if dtype in VISUAL_DTYPES:
        return _image_to_hwc_uint8(value)
    if dtype == "string":
        return _decode_text(value)

    expected_shape = tuple(feature.get("shape", ()))
    array = np.asarray(value)
    if array.shape == () and expected_shape == (1,):
        array = array.reshape(1)
    elif expected_shape and array.shape != expected_shape and array.size == math.prod(expected_shape):
        array = array.reshape(expected_shape)
    return array.astype(np.dtype(dtype), copy=False)


def _write_feature_dataset(
    feature_group: h5py.Group,
    key: str,
    values: list[Any],
    feature: dict[str, Any],
) -> None:
    dtype = _feature_dtype(feature)
    if dtype == "string":
        string_dtype = h5py.string_dtype(encoding="utf-8")
        dataset = feature_group.create_dataset(
            key,
            data=np.asarray([_decode_text(value) for value in values], dtype=object),
            dtype=string_dtype,
        )
    else:
        dataset = feature_group.create_dataset(key, data=np.stack(values), compression="gzip")
    dataset.attrs["feature_json"] = json.dumps(_json_ready(feature), ensure_ascii=False)
    if dtype in VISUAL_DTYPES:
        dataset.attrs["storage_layout"] = "HWC"


def _read_feature_frame(dataset: h5py.Dataset, feature: dict[str, Any], frame_index: int) -> Any:
    dtype = _feature_dtype(feature)
    value = dataset[frame_index]
    if dtype == "string":
        return _decode_text(value)
    if dtype in VISUAL_DTYPES:
        return np.asarray(value, dtype=np.uint8)
    expected_shape = tuple(feature.get("shape", ()))
    array = np.asarray(value, dtype=np.dtype(dtype))
    if expected_shape and array.shape != expected_shape:
        array = array.reshape(expected_shape)
    return array


def _image_to_hwc_uint8(value: Any) -> np.ndarray:
    array = np.asarray(value)
    if array.ndim != 3:
        raise ValueError(f"画像 feature は 3 次元配列が必要です: shape={array.shape}")
    if array.shape[0] in {1, 3, 4} and array.shape[-1] not in {1, 3, 4}:
        array = np.transpose(array, (1, 2, 0))
    if array.shape[-1] == 1:
        array = np.repeat(array, 3, axis=-1)
    if array.shape[-1] == 4:
        array = array[..., :3]
    if np.issubdtype(array.dtype, np.floating):
        max_value = float(np.nanmax(array)) if array.size else 1.0
        if max_value <= 1.0:
            array = array * 255.0
        array = np.clip(array, 0, 255)
    return array.astype(np.uint8, copy=False)


def _features_for_lerobot_create(features: dict[str, dict], *, visual_storage: str) -> dict[str, dict]:
    if visual_storage not in {"image", "video"}:
        raise ValueError("visual_storage は 'image' か 'video' を指定してください。")
    output: dict[str, dict] = {}
    for key, value in features.items():
        if key in DEFAULT_FEATURE_KEYS:
            continue
        feature = dict(value)
        if feature.get("dtype") in VISUAL_DTYPES:
            feature["dtype"] = visual_storage
            shape = tuple(feature.get("shape", ()))
            if len(shape) == 3:
                if shape[-1] in {1, 3, 4}:
                    h, w, c = shape
                    feature["shape"] = (c if c != 4 else 3, h, w)
                else:
                    feature["shape"] = shape
                feature["names"] = ["channels", "height", "width"]
        else:
            feature["shape"] = tuple(feature.get("shape", ()))
        output[key] = feature
    return output


def _episode_info(dataset: Any, episode_index: int) -> dict[str, Any]:
    episodes = dataset.meta.episodes
    item = episodes[episode_index]
    return _json_ready(item)


def _task_map(dataset: Any) -> dict[int, str]:
    tasks = getattr(dataset.meta, "tasks", None)
    if tasks is None:
        return {}
    mapping: dict[int, str] = {}
    for task, row in tasks.iterrows():
        try:
            mapping[int(row["task_index"])] = str(task)
        except Exception:
            continue
    return mapping


def _task_for_row(row: dict[str, Any], task_map: dict[int, str]) -> str:
    if "task" in row:
        return _decode_text(row["task"])
    if "task_index" in row:
        value = row["task_index"]
        if _is_torch_tensor(value):
            value = value.item()
        if isinstance(value, np.ndarray):
            value = value.item() if value.shape == () or value.size == 1 else value.flat[0]
        return task_map.get(int(value), f"task_{int(value)}")
    return "converted episode"


def _read_episode_tasks(episode_group: h5py.Group, length: int) -> list[str]:
    if "tasks" in episode_group:
        return [_decode_text(value) for value in episode_group["tasks"][:]]
    if "tasks_json" in episode_group.attrs:
        tasks = json.loads(episode_group.attrs["tasks_json"])
        if tasks:
            return [str(tasks[0])] * length
    return ["converted episode"] * length


def _preview_hdf5_episode(
    episode_group: h5py.Group,
    features: dict[str, dict],
) -> dict[str, Any]:
    feature_group = episode_group["features"]
    length = int(episode_group.attrs["length"])
    tasks = _read_episode_tasks(episode_group, length)
    row: dict[str, Any] = {
        "episode_index": int(episode_group.attrs.get("episode_index", _episode_index_from_name(episode_group.name))),
        "length": length,
        "tasks": _compact_tasks(tasks),
        "first_frame": 0 if length else None,
        "last_frame": length - 1 if length else None,
    }
    for key, feature in features.items():
        if key not in feature_group:
            continue
        if feature.get("dtype") in VISUAL_DTYPES:
            row[key] = _episode_feature_summary(feature_group[key], visual=True)
        else:
            row[key] = _episode_feature_summary(feature_group[key], visual=False)
    return row


def _preview_lerobot_episode(
    episode_info: dict[str, Any],
    first_row: dict[str, Any],
    features: dict[str, dict],
    task_map: dict[int, str],
) -> dict[str, Any]:
    start = int(episode_info.get("dataset_from_index", 0))
    end = int(episode_info.get("dataset_to_index", start + episode_info.get("length", 0)))
    length = int(episode_info.get("length", max(0, end - start)))
    tasks = episode_info.get("tasks")
    if not tasks and first_row:
        tasks = [_task_for_row(first_row, task_map)]
    elif not tasks:
        tasks = []
    row: dict[str, Any] = {
        "episode_index": int(episode_info.get("episode_index", 0)),
        "length": length,
        "dataset_from_index": start,
        "dataset_to_index": end,
        "tasks": _compact_tasks(tasks),
        "first_frame_index": _compact_value(first_row.get("frame_index")) if first_row else None,
    }
    for key, feature in features.items():
        if key not in first_row:
            continue
        if feature.get("dtype") in VISUAL_DTYPES:
            value = first_row[key]
            if _is_torch_tensor(value):
                value = value.detach().cpu().numpy()
            row[f"{key} first"] = f"image{tuple(np.asarray(value).shape)}"
        elif key not in {"index", "episode_index", "task_index"}:
            row[f"{key} first"] = _compact_value(first_row[key])
    return row


def _episode_feature_summary(dataset: h5py.Dataset, *, visual: bool) -> Any:
    if len(dataset) == 0:
        return "empty"
    if visual:
        return f"{len(dataset)} frames, first image{tuple(dataset[0].shape)}"
    first = _compact_value(dataset[0])
    last = _compact_value(dataset[-1]) if len(dataset) > 1 else first
    if first == last:
        return f"{len(dataset)} frames, value={first}"
    return f"{len(dataset)} frames, first={first}, last={last}"


def _preview_hdf5_episode_video(
    episode_group: h5py.Group,
    features: dict[str, dict],
    *,
    fps: int,
    max_video_frames: int = 300,
) -> str | None:
    feature_group = episode_group["features"]
    visual_key = _first_visual_key(features, feature_group)
    if visual_key is None:
        return None

    dataset = feature_group[visual_key]
    frame_indices = _sample_indices(len(dataset), max_video_frames)
    frames = [_image_to_hwc_uint8(dataset[index]) for index in frame_indices]
    return _write_preview_video(frames, fps=fps)


def _preview_lerobot_episode_video(
    dataset: Any,
    episode_info: dict[str, Any],
    features: dict[str, dict],
    *,
    max_video_frames: int = 300,
) -> str | None:
    visual_key = _first_visual_key(features)
    if visual_key is None:
        return None

    start = int(episode_info.get("dataset_from_index", 0))
    end = int(episode_info.get("dataset_to_index", start + episode_info.get("length", 0)))
    frame_indices = [start + index for index in _sample_indices(max(0, end - start), max_video_frames)]
    frames = []
    for frame_index in frame_indices:
        row = dataset[frame_index]
        if visual_key not in row:
            continue
        frames.append(_image_to_hwc_uint8(row[visual_key]))
    return _write_preview_video(frames, fps=int(dataset.fps))


def _first_visual_key(features: dict[str, dict], feature_group: h5py.Group | None = None) -> str | None:
    for key, feature in features.items():
        if feature.get("dtype") in VISUAL_DTYPES and (feature_group is None or key in feature_group):
            return key
    return None


def _sample_indices(length: int, max_items: int) -> list[int]:
    if length <= 0:
        return []
    if length <= max_items:
        return list(range(length))
    return sorted({int(index) for index in np.linspace(0, length - 1, max_items)})


def _write_preview_video(frames: list[np.ndarray], *, fps: int) -> str | None:
    if not frames:
        return None

    try:
        import imageio.v2 as imageio
    except ImportError as exc:  # pragma: no cover - dependency is declared in pyproject
        raise RuntimeError(
            "episode 再生プレビューには imageio[ffmpeg] が必要です。`pip install -e .` を再実行してください。"
        ) from exc

    normalized_frames = _normalize_video_frames(frames)
    fd, output_name = tempfile.mkstemp(prefix="lerobot_episode_", suffix=".mp4")
    os.close(fd)
    output = Path(output_name)
    writer = imageio.get_writer(
        output,
        fps=max(1, int(fps)),
        codec="libx264",
        quality=8,
        macro_block_size=1,
    )
    try:
        for frame in normalized_frames:
            writer.append_data(frame)
    finally:
        writer.close()
    return str(output)


def _normalize_video_frames(frames: list[np.ndarray]) -> list[np.ndarray]:
    first = _ensure_even_sized_frame(_image_to_hwc_uint8(frames[0]))
    target_size = (first.shape[1], first.shape[0])
    normalized = [first]
    for frame in frames[1:]:
        image = _ensure_even_sized_frame(_image_to_hwc_uint8(frame))
        if (image.shape[1], image.shape[0]) != target_size:
            image = np.asarray(Image.fromarray(image).resize(target_size, Image.Resampling.BILINEAR))
        normalized.append(image)
    return normalized


def _ensure_even_sized_frame(frame: np.ndarray) -> np.ndarray:
    height, width = frame.shape[:2]
    pad_height = height % 2
    pad_width = width % 2
    if not pad_height and not pad_width:
        return frame
    return np.pad(frame, ((0, pad_height), (0, pad_width), (0, 0)), mode="edge")


def _compact_tasks(tasks: Any) -> str:
    if tasks is None:
        return ""
    if isinstance(tasks, str):
        return tasks
    unique_tasks = []
    for task in tasks:
        text = _decode_text(task)
        if text not in unique_tasks:
            unique_tasks.append(text)
    if len(unique_tasks) <= 3:
        return " | ".join(unique_tasks)
    return " | ".join(unique_tasks[:3]) + f" | ... (+{len(unique_tasks) - 3})"


def _episode_index_from_name(name: str) -> int:
    try:
        return int(Path(name).name)
    except ValueError:
        return 0


def _compact_value(value: Any) -> Any:
    if _is_torch_tensor(value):
        value = value.detach().cpu().numpy()
    if isinstance(value, bytes):
        return value.decode("utf-8")
    array = np.asarray(value)
    if array.shape == ():
        item = array.item()
        return item.decode("utf-8") if isinstance(item, bytes) else item
    flat = array.reshape(-1)
    if flat.size <= 5:
        return [x.item() if hasattr(x, "item") else x for x in flat]
    head = ", ".join(f"{float(x):.4g}" for x in flat[:5])
    return f"[{head}, ...] shape={tuple(array.shape)}"


def _read_json_dataset(group: h5py.Group, name: str) -> Any:
    return json.loads(_decode_text(group[name][()]))


def _write_json_dataset(group: h5py.Group, name: str, value: Any) -> None:
    string_dtype = h5py.string_dtype(encoding="utf-8")
    group.create_dataset(name, data=json.dumps(_json_ready(value), ensure_ascii=False), dtype=string_dtype)


def _sorted_episode_names(h5: h5py.File) -> list[str]:
    if "episodes" not in h5:
        return []
    return sorted(h5["episodes"].keys())


def _json_ready(value: Any) -> Any:
    if _is_torch_tensor(value):
        return _json_ready(value.detach().cpu().numpy())
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    return value


def _decode_text(value: Any) -> str:
    if _is_torch_tensor(value):
        value = value.detach().cpu().numpy()
    if isinstance(value, np.ndarray):
        if value.shape == ():
            value = value.item()
        elif value.size == 1:
            value = value.reshape(-1)[0]
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


def _is_torch_tensor(value: Any) -> bool:
    return value.__class__.__module__.startswith("torch") and hasattr(value, "detach")


def _infer_local_repo_id(path: Path) -> str:
    if len(path.parts) >= 2:
        return f"local/{path.name}"
    return "local/dataset"


def _prepare_file_output(path: Path, *, overwrite: bool) -> None:
    if path.exists():
        if not overwrite:
            raise FileExistsError(f"{path} は既に存在します。上書きする場合は overwrite=True を指定してください。")
        if path.is_dir():
            raise IsADirectoryError(path)
        path.unlink()


def _prepare_directory_output(path: Path, *, overwrite: bool) -> None:
    if path.exists():
        if not overwrite:
            raise FileExistsError(f"{path} は既に存在します。上書きする場合は overwrite=True を指定してください。")
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()
