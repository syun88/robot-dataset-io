from __future__ import annotations

import argparse
import json
from pathlib import Path

from .bridge import from_hdf5_to_lerobot, inspect_source, to_hdf5
from .config import default_repo_id


def main() -> None:
    parser = argparse.ArgumentParser(prog="lerobot-hdf5")
    subparsers = parser.add_subparsers(dest="command", required=True)

    inspect_parser = subparsers.add_parser("inspect", help="LeRobotDataset または HDF5 の内容を確認する")
    inspect_parser.add_argument("source")
    inspect_parser.add_argument("--repo-id")
    inspect_parser.add_argument(
        "--max-preview-episodes",
        "--max-preview-frames",
        dest="max_preview_frames",
        metavar="MAX_PREVIEW_EPISODES",
        type=int,
        default=6,
        help="プレビュー表示する episode 数",
    )

    to_parser = subparsers.add_parser("to-hdf5", help="LeRobotDataset を HDF5 に変換する")
    to_parser.add_argument("--input", required=True)
    to_parser.add_argument("--output", required=True)
    to_parser.add_argument("--repo-id")
    to_parser.add_argument("--episodes", help="例: 0,1,2")
    to_parser.add_argument("--skip-visual", action="store_true", help="画像/動画フレームを HDF5 に含めない")
    to_parser.add_argument("--overwrite", action="store_true")
    to_parser.add_argument("--push-to-hub", action="store_true")
    to_parser.add_argument("--hub-repo-id")
    to_parser.add_argument("--private", action="store_true")

    from_parser = subparsers.add_parser("from-hdf5", help="HDF5 を LeRobotDataset に変換する")
    from_parser.add_argument("--input", required=True)
    from_parser.add_argument("--output", required=True)
    from_parser.add_argument("--repo-id", default=default_repo_id())
    from_parser.add_argument("--visual-storage", choices=["image", "video"], default="image")
    from_parser.add_argument("--fps", type=int)
    from_parser.add_argument("--robot-type")
    from_parser.add_argument("--overwrite", action="store_true")
    from_parser.add_argument("--push-to-hub", action="store_true")
    from_parser.add_argument("--private", action="store_true")

    ui_parser = subparsers.add_parser("ui", help="Gradio UI を起動する")
    ui_parser.add_argument("--host", default="127.0.0.1")
    ui_parser.add_argument("--port", type=int, default=7860)
    ui_parser.add_argument("--port-search-limit", type=int, default=20, help="指定ポートが使用中の場合に探す追加ポート数")
    ui_parser.add_argument("--share", action="store_true")

    sample_parser = subparsers.add_parser("sample-hdf5", help="動作確認用の小さい HDF5 を作る")
    sample_parser.add_argument("--output", default="examples/sample_bridge.hdf5")
    sample_parser.add_argument("--overwrite", action="store_true")

    args = parser.parse_args()

    if args.command == "inspect":
        _print_json(inspect_source(args.source, repo_id=args.repo_id, max_preview_frames=args.max_preview_frames))
    elif args.command == "to-hdf5":
        result = to_hdf5(
            args.input,
            args.output,
            repo_id=args.repo_id,
            episodes=_parse_episodes(args.episodes),
            include_visual=not args.skip_visual,
            overwrite=args.overwrite,
            push_to_hub=args.push_to_hub,
            hub_repo_id=args.hub_repo_id,
            private=args.private,
        )
        _print_json(result.summary | {"output_path": result.output_path, "uploaded_repo": result.uploaded_repo})
    elif args.command == "from-hdf5":
        result = from_hdf5_to_lerobot(
            args.input,
            args.output,
            repo_id=args.repo_id,
            visual_storage=args.visual_storage,
            overwrite=args.overwrite,
            push_to_hub=args.push_to_hub,
            private=args.private,
            fps=args.fps,
            robot_type=args.robot_type,
        )
        _print_json(result.summary | {"output_path": result.output_path, "uploaded_repo": result.uploaded_repo})
    elif args.command == "ui":
        from .ui import launch

        launch(host=args.host, port=args.port, share=args.share, port_search_limit=args.port_search_limit)
    elif args.command == "sample-hdf5":
        from .sample import create_sample_hdf5

        path = create_sample_hdf5(Path(args.output), overwrite=args.overwrite)
        _print_json(inspect_source(str(path)))


def _parse_episodes(value: str | None) -> list[int] | None:
    if not value:
        return None
    return [int(part.strip()) for part in value.split(",") if part.strip()]


def _print_json(value: dict) -> None:
    printable = dict(value)
    printable.pop("preview_image", None)
    printable.pop("preview_video", None)
    print(json.dumps(printable, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
