#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

if [[ -z "${PYTHON_BIN:-}" ]]; then
  if command -v python3.12 >/dev/null 2>&1; then
    PYTHON_BIN="python3.12"
  else
    PYTHON_BIN="python3"
  fi
fi

echo "Using Python: $($PYTHON_BIN --version)"
"$PYTHON_BIN" -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -e .

echo "HF_USER=${HF_USER:-}"
if [[ -n "${HF_USER:-}" ]]; then
  printf "HF_USER=%s\n" "$HF_USER" > .env
  echo "HF_USER を .env のデフォルト設定として保存しました。"
else
  echo "HF_USER が未設定です。Hugging Face にアップロードする場合はログインが必要です。"
  read -r -p "今 Hugging Face CLI で login しますか? [y/N] " LOGIN_ANSWER
  if [[ "$LOGIN_ANSWER" =~ ^[Yy]$ ]]; then
    hf auth login
    read -r -p "デフォルトの HF_USER を入力してください（例: your-name）: " HF_USER_INPUT
    if [[ -n "$HF_USER_INPUT" ]]; then
      printf "HF_USER=%s\n" "$HF_USER_INPUT" > .env
      echo "HF_USER を .env に保存しました。"
    else
      echo "# HF_USER is not configured" > .env
    fi
  else
    echo "# HF_USER is not configured" > .env
    echo "後で使う場合: export HF_USER=your-name && hf auth login"
  fi
fi

echo
echo "セットアップ完了:"
echo "  source .venv/bin/activate"
echo "  lerobot-hdf5 ui"
echo "  lerobot-hdf5 --help"
