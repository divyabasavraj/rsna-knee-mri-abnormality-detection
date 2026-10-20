#!/bin/zsh
# Waits for the manifest listing + current download to finish, then downloads the
# remaining subset studies and preprocesses everything. Safe to re-run.
cd "$(dirname "$0")/.."
PY=.venv/bin/python
while pgrep -f src/list_files.py >/dev/null; do sleep 60; done
echo "[$(date +%H:%M)] manifest done"
while pgrep -f src/download_subset.py >/dev/null; do sleep 60; done
echo "[$(date +%H:%M)] first download batch done; fetching the rest"
$PY src/download_subset.py --n-random 142 --workers 16
echo "[$(date +%H:%M)] download done; preprocessing"
$PY src/preprocess.py --workers 4
echo "[$(date +%H:%M)] ALL DONE: $(ls data/processed/*.npz | wc -l) studies preprocessed"
