#!/usr/bin/env bash
set -euo pipefail

IMG="${1:-}"
PROMPT="${2:-}"

if [[ -z "${IMG}" ]]; then
  echo "Usage: $0 <image_path> [prompt]"
  exit 1
fi

if [[ ! -d .venv ]]; then
  python -m venv .venv
fi
source .venv/bin/activate

pip install -r requirements.txt

# Install Torch CPU by default if not present
python - <<'PY'
try:
    import torch, torchvision, torchaudio
    print('torch ok')
except Exception:
    import os
    os.system('pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu')
PY

if [[ -n "${PROMPT}" ]]; then
  python main.py --image "${IMG}" --prompt "${PROMPT}"
else
  echo "No prompt provided; expecting --audio usage."
  exit 2
fi


