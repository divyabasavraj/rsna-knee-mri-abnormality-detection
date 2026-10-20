#!/bin/zsh
# Push the preprocess notebook as N separate Kaggle notebooks, one per shard of the studies.
#   ./kaggle/push_preprocess_shards.sh 384 3     # 384 px, 3 shards -> rsna-knee-preprocess384-s0 / -s1 / -s2
# Why: one notebook can save at most ~20 GB of output. 384 px npz files are ~40 GB in total
# (2.25x the 18 GB at 256 px), so each shard notebook saves about a third of them.
# The train notebook then lists all the shard notebooks as inputs and merges them on its SSD.
# Each shard is CPU-only, so this uses no GPU quota.
set -e
cd "$(dirname "$0")/.."
KAGGLE=.venv/bin/kaggle
SIZE=${1:?usage: $0 SIZE N_SHARDS}
N=${2:?usage: $0 SIZE N_SHARDS}

for k in $(seq 0 $((N - 1))); do
  DIR=kaggle/preprocess${SIZE}_s$k
  rm -rf "$DIR" && mkdir -p "$DIR"
  # same notebook as kaggle/preprocess, only the two knob lines changed (python: the notebook is JSON)
  .venv/bin/python - "$SIZE" "$k/$N" "$DIR/preprocess_notebook.ipynb" <<'PY'
import json, sys
size, shard, out = sys.argv[1:]
nb = json.load(open("kaggle/preprocess/preprocess_notebook.ipynb"))
hits = 0
for cell in nb["cells"]:
    for i, line in enumerate(cell["source"]):
        if line.startswith("SIZE  = 256 "):
            cell["source"][i] = line.replace("SIZE  = 256 ", f"SIZE  = {size} ", 1); hits += 1
        elif line.startswith('SHARD = "0/1"'):
            cell["source"][i] = line.replace('"0/1"', f'"{shard}"', 1); hits += 1
assert hits == 2, f"expected 2 knob lines, changed {hits}"
json.dump(nb, open(out, "w"), indent=1)
PY
  cat > "$DIR/kernel-metadata.json" <<JSON
{
  "id": "divyabasavraj25/rsna-knee-preprocess${SIZE}-s$k",
  "title": "RSNA Knee Preprocess${SIZE} s$k",
  "code_file": "preprocess_notebook.ipynb",
  "language": "python",
  "kernel_type": "notebook",
  "is_private": true,
  "enable_gpu": false,
  "enable_internet": true,
  "dataset_sources": ["divyabasavraj25/rsna-knee-code"],
  "competition_sources": ["rsna-knee-abnormality-detection"],
  "kernel_sources": []
}
JSON
  echo "shard $k/$N -> $DIR"
  if [[ "$3" != "--dry-run" ]]; then $KAGGLE kernels push -p "$DIR"; fi
done
