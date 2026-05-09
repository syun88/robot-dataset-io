# LeRobot HDF5 Bridge

LeRobotDataset v3.0 と HDF5 を双方向に変換するための小さなツールです。Gradio UI で入力/出力データセットを確認しながら変換できます。

## 確認した前提

2026-05-09 時点で PyPI の `lerobot` 最新は `0.5.1` です。このリポジトリも `lerobot==0.5.1` を固定しています。

LeRobotDataset v3.0 は、低次元の時系列を Parquet、画像/動画を MP4 または image、メタデータを JSON/Parquet に分けて保存します。変換では現行 API の `LeRobotDataset.create(...)`、`add_frame(...)`、`save_episode(...)`、`finalize()`、`push_to_hub()` を使います。

参考:

- [PyPI: lerobot](https://pypi.org/project/lerobot/)
- [LeRobotDataset v3.0 docs](https://huggingface.co/docs/lerobot/lerobot-dataset-v3)
- [Using Dataset Tools](https://huggingface.co/docs/lerobot/using_dataset_tools)
- [h5py datasets](https://docs.h5py.org/en/stable/high/dataset.html)
- [h5py strings](https://docs.h5py.org/en/stable/strings.html)

## セットアップ

```bash
git clone <this-repo>
cd lerobot-hdf5-bridge
./install_app.sh
source .venv/bin/activate
```

`install_app.sh` は以下を行います。

- `.venv` を作成
- `pip install -e .` で必要ライブラリをインストール
- `echo $HF_USER` 相当の確認
- `HF_USER` があれば `.env` に保存
- `HF_USER` がなければ Hugging Face CLI login を実行するか確認

後から設定する場合:

```bash
export HF_USER=your-hf-user
hf auth login
```

## UI の起動

```bash
lerobot-hdf5 ui
```

ブラウザで `http://127.0.0.1:7860` を開きます。
`7860` が使用中の場合は `7861` 以降の空きポートを自動で探します。明示する場合は `lerobot-hdf5 ui --port 7861` を使ってください。

UI でできること:

- ローカル LeRobotDataset、HDF5、Hugging Face dataset URL の入力
- 入力データセットの概要、episode 単位のプレビュー表、先頭 episode の再生プレビュー確認
- `LeRobot → HDF5` と `HDF5 → LeRobot` の変換方向選択
- 保存先パスの指定
- 画像/動画フレームを HDF5 に含めるかの切り替え
- HDF5 から戻すときの visual 保存形式を `image` / `video` で選択
- Hugging Face Hub へのアップロード ON/OFF、repo_id、private 設定
- 変換後出力の自動 inspect

## CLI

入力確認:

```bash
lerobot-hdf5 inspect /path/to/lerobot_dataset --repo-id local/my_dataset
lerobot-hdf5 inspect /path/to/data.hdf5
lerobot-hdf5 inspect https://huggingface.co/datasets/lerobot/pusht
```

LeRobotDataset から HDF5:

```bash
lerobot-hdf5 to-hdf5 \
  --input /path/to/lerobot_dataset \
  --repo-id local/my_dataset \
  --output /path/to/output.hdf5 \
  --overwrite
```

Hugging Face 上の dataset から HDF5:

```bash
lerobot-hdf5 to-hdf5 \
  --input https://huggingface.co/datasets/lerobot/pusht \
  --output ./pusht.hdf5
```

HDF5 から LeRobotDataset:

```bash
lerobot-hdf5 from-hdf5 \
  --input /path/to/input.hdf5 \
  --output /path/to/output_lerobot \
  --repo-id "$HF_USER/output_lerobot" \
  --visual-storage image \
  --overwrite
```

変換後に Hub へアップロード:

```bash
lerobot-hdf5 from-hdf5 \
  --input ./input.hdf5 \
  --output ./output_lerobot \
  --repo-id "$HF_USER/output_lerobot" \
  --push-to-hub
```

HDF5 ファイル自体を Hub dataset repo にアップロード:

```bash
lerobot-hdf5 to-hdf5 \
  --input ./local_lerobot \
  --repo-id local/local_lerobot \
  --output ./local_lerobot.hdf5 \
  --push-to-hub \
  --hub-repo-id "$HF_USER/local_lerobot_hdf5"
```

## HDF5 スキーマ

このツールの HDF5 は以下の構造です。

```text
root
├── attrs
│   ├── schema_version
│   ├── fps
│   └── visual_frames_included
├── metadata
│   ├── info_json
│   ├── features_json
│   └── tasks_json
└── episodes
    └── 000000
        ├── attrs: episode_index, length
        ├── tasks
        └── features
            ├── observation.state
            ├── action
            └── observation.images.front
```

画像/動画 feature は HDF5 内では `uint8` の HWC 配列として保存します。LeRobot に戻すときは `feature_json` の shape をもとに `image` または `video` feature として `add_frame(...)` に渡します。

## 動作確認用サンプル

```bash
lerobot-hdf5 sample-hdf5 --output ./examples/sample.hdf5 --overwrite
lerobot-hdf5 inspect ./examples/sample.hdf5
lerobot-hdf5 from-hdf5 \
  --input ./examples/sample.hdf5 \
  --output ./examples/sample_lerobot \
  --repo-id local/sample_lerobot \
  --overwrite
lerobot-hdf5 to-hdf5 \
  --input ./examples/sample_lerobot \
  --repo-id local/sample_lerobot \
  --output ./examples/sample_roundtrip.hdf5 \
  --overwrite
```

## 注意点

- `--visual-storage video` は LeRobot 側の動画エンコードを使うため、環境によっては ffmpeg/codec の追加設定が必要です。まずは `image` を推奨します。
- 大きい dataset で `HDF5 に画像/動画フレームを含める` を ON にすると、HDF5 ファイルはかなり大きくなります。
- ローカル LeRobotDataset を読む場合、`--repo-id` は Hub に存在しない `local/name` でも構いません。
