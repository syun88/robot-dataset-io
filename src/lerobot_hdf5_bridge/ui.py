from __future__ import annotations

import socket
import traceback
from pathlib import Path
from typing import Any

import gradio as gr
import pandas as pd

from .bridge import from_hdf5_to_lerobot, inspect_source, to_hdf5
from .config import default_repo_id, get_hf_user


def launch(host: str = "127.0.0.1", port: int = 7860, share: bool = False, port_search_limit: int = 20) -> None:
    app = build_app()
    selected_port = _find_available_port(host, port, port_search_limit)
    if selected_port != port:
        print(f"Port {port} is busy. Starting UI on {selected_port} instead.")
    app.launch(server_name=host, server_port=selected_port, share=share)


def _find_available_port(host: str, start_port: int, search_limit: int) -> int:
    if search_limit < 0:
        raise ValueError("port_search_limit must be 0 or greater.")

    for candidate in range(start_port, start_port + search_limit + 1):
        if _is_port_available(host, candidate):
            return candidate
    raise OSError(
        f"Cannot find empty port in range: {start_port}-{start_port + search_limit}. "
        "Pass --port or increase --port-search-limit."
    )


def _is_port_available(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        return sock.connect_ex((host, port)) != 0


def build_app() -> gr.Blocks:
    hf_user = get_hf_user()
    with gr.Blocks(title="LeRobot HDF5 Bridge") as app:
        gr.Markdown("# LeRobot HDF5 Bridge")

        with gr.Row():
            input_source = gr.Textbox(
                label="入力データセット",
                placeholder="/path/to/lerobot または /path/to/file.hdf5 または https://huggingface.co/datasets/user/name",
                scale=3,
            )
            input_repo_id = gr.Textbox(label="入力 repo_id（ローカル LeRobot 用・任意）", scale=1)

        with gr.Row():
            inspect_button = gr.Button("入力を確認", variant="secondary")
            direction = gr.Radio(
                ["LeRobot → HDF5", "HDF5 → LeRobot"],
                value="LeRobot → HDF5",
                label="変換方向",
            )
            convert_button = gr.Button("形式変換", variant="primary")

        with gr.Row():
            output_path = gr.Textbox(label="保存先", placeholder="/path/to/output.hdf5 または /path/to/output_lerobot")
            overwrite = gr.Checkbox(label="保存先を上書き", value=False)

        with gr.Row():
            include_visual = gr.Checkbox(label="HDF5 に画像/動画フレームを含める", value=True)
            visual_storage = gr.Dropdown(["image", "video"], value="image", label="HDF5 → LeRobot の画像保存形式")
            fps = gr.Number(label="FPS 上書き（任意）", value=None, precision=0)

        with gr.Accordion("Hugging Face アップロード設定", open=False):
            upload = gr.Checkbox(label="変換後に Hugging Face Hub へアップロード", value=False)
            hub_repo_id = gr.Textbox(
                label="アップロード先 repo_id",
                value=default_repo_id("converted-dataset") if hf_user else "",
                placeholder="user/dataset-name",
            )
            private = gr.Checkbox(label="private dataset として作成", value=False)
            gr.Markdown(f"検出された HF_USER: `{hf_user or '未設定'}`")

        with gr.Row():
            summary_json = gr.JSON(label="概要")
            preview_table = gr.Dataframe(label="エピソードプレビュー", interactive=False)
            preview_video = gr.Video(label="先頭 episode の再生プレビュー", interactive=False)

        status = gr.Textbox(label="ログ", lines=5)

        inspect_button.click(
            fn=_inspect_ui,
            inputs=[input_source, input_repo_id],
            outputs=[summary_json, preview_table, preview_video, status],
        )
        convert_button.click(
            fn=_convert_ui,
            inputs=[
                direction,
                input_source,
                input_repo_id,
                output_path,
                overwrite,
                include_visual,
                visual_storage,
                fps,
                upload,
                hub_repo_id,
                private,
            ],
            outputs=[summary_json, preview_table, preview_video, status],
        )

    return app


def _inspect_ui(source: str, repo_id: str):
    try:
        summary = inspect_source(source, repo_id=repo_id or None, include_preview_video=True)
        return _format_summary(summary, "入力確認が完了しました。")
    except Exception as exc:
        return {}, pd.DataFrame(), None, _error_text(exc)


def _convert_ui(
    direction: str,
    source: str,
    repo_id: str,
    output_path: str,
    overwrite: bool,
    include_visual: bool,
    visual_storage: str,
    fps: float | None,
    upload: bool,
    hub_repo_id: str,
    private: bool,
):
    try:
        if direction == "LeRobot → HDF5":
            result = to_hdf5(
                source,
                output_path,
                repo_id=repo_id or None,
                include_visual=include_visual,
                overwrite=overwrite,
                push_to_hub=upload,
                hub_repo_id=hub_repo_id or None,
                private=private,
            )
            summary = inspect_source(result.output_path, include_preview_video=True)
        else:
            target_repo_id = hub_repo_id or default_repo_id(Path(output_path).name or "converted-dataset")
            result = from_hdf5_to_lerobot(
                source,
                output_path,
                repo_id=target_repo_id,
                visual_storage=visual_storage,
                overwrite=overwrite,
                push_to_hub=upload,
                private=private,
                fps=int(fps) if fps else None,
            )
            summary = inspect_source(result.output_path, repo_id=target_repo_id, include_preview_video=True)
        upload_text = f"\nUploaded: {result.uploaded_repo}" if result.uploaded_repo else ""
        return _format_summary(summary, f"変換が完了しました: {result.output_path}{upload_text}")
    except Exception as exc:
        return {}, pd.DataFrame(), None, _error_text(exc)


def _format_summary(summary: dict[str, Any], status: str):
    preview_rows = summary.pop("preview_rows", [])
    preview_video = summary.pop("preview_video", None)
    return summary, pd.DataFrame(preview_rows), preview_video, status


def _error_text(exc: Exception) -> str:
    return f"{type(exc).__name__}: {exc}\n\n{traceback.format_exc(limit=6)}"
