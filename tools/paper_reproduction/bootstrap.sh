#!/usr/bin/env bash
set -euo pipefail
ROOT=/home/machina/paper-reproductions-20260926
mkdir -p "$ROOT" "$OUT"
date -u
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv
[ "$(df --output=avail -BG /home/machina | tail -1 | tr -dc '0-9')" -ge 20 ] || { echo "Less than 20GiB free; stop without deleting anything"; exit 2; }
if [ ! -d "$ROOT/TxPert/.git" ]; then git clone https://github.com/valence-labs/TxPert.git "$ROOT/TxPert"; fi
git -C "$ROOT/TxPert" checkout --detach 08d82eea86746b044cf7531f4ec8c5f60e1cb73f
printf '
08d82eea86746b044cf7531f4ec8c5f60e1cb73fNED SOURCE
'; git -C "$ROOT/TxPert" rev-parse HEAD
if command -v uv >/dev/null 2>&1; then UV=$(command -v uv); elif [ -x /home/machina/.local/bin/uv ]; then UV=/home/machina/.local/bin/uv; else
  /home/machina/rico/.venv/bin/python -m pip install --target "$ROOT/bootstrap" uv
  UV="$ROOT/bootstrap/bin/uv"
fi
if [ ! -x "$ROOT/env/bin/python" ]; then "$UV" venv --python 3.12 "$ROOT/env"; fi
"$UV" pip install --python "$ROOT/env/bin/python" torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
"$UV" pip install --python "$ROOT/env/bin/python" numpy==1.26.4 scipy==1.15.2 pandas==2.2.3 anndata==0.11.4 scanpy==1.11.1 lightning==2.5.1 torchmetrics==1.7.1 torch-geometric==2.6.1 timm==1.0.15 hydra-core==1.3.2 loguru==0.7.3 requests==2.32.3 joblib==1.4.2 h5py==3.13.0 scikit-learn==1.5.2 matplotlib==3.10.1 pytest==8.3.5
"$UV" pip install --python "$ROOT/env/bin/python" torch-scatter==2.1.2 torch-sparse==0.6.18 -f https://data.pyg.org/whl/torch-2.6.0+cu124.html
"$UV" pip freeze --python "$ROOT/env/bin/python" > "$OUT/environment.lock.txt"
PYTHONPATH="$ROOT/TxPert" "$ROOT/env/bin/python" tools/paper_reproduction/assets.py --root "$ROOT" --out "$OUT"
