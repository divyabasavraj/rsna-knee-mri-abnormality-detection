#!/bin/zsh
# Bundle our source + labels into a private Kaggle dataset so notebooks can import them.
#   ./kaggle/push_code_dataset.sh          # first time: creates the dataset
#   ./kaggle/push_code_dataset.sh update   # afterwards: uploads a new version
# The dataset then appears in notebooks at /kaggle/input/rsna-knee-code/
set -e
cd "$(dirname "$0")/.."
KAGGLE=.venv/bin/kaggle
BUNDLE=kaggle/code_dataset

rm -rf "$BUNDLE" && mkdir -p "$BUNDLE/src"
cp src/paths.py src/dicom_utils.py src/preprocess.py src/dataset.py src/model.py src/train.py src/labels.py src/predict.py src/orientation.py "$BUNDLE/src/"
cp data/labels.csv "$BUNDLE/"
# medial/lateral orientation table, made by the kaggle/orient notebook (absent until that has run once)
if [[ -f data/orientation_train.csv ]]; then cp data/orientation_train.csv "$BUNDLE/"; fi
# calibrated labels (src/labels.py --calibrate), used by train.py --train-labels labels_calibrated.csv
if [[ -f data/labels_calibrated.csv ]]; then cp data/labels_calibrated.csv "$BUNDLE/"; fi
cat > "$BUNDLE/dataset-metadata.json" <<'JSON'
{
  "title": "RSNA Knee Code",
  "id": "divyabasavraj25/rsna-knee-code",
  "licenses": [{"name": "CC0-1.0"}]
}
JSON

echo "bundle contents:"; find "$BUNDLE" -type f | sort | xargs ls -la | awk '{print "  " $5 "\t" $9}'
if [[ "$1" == "update" ]]; then
  $KAGGLE datasets version -p "$BUNDLE" -m "code update $(date +%Y-%m-%d_%H:%M)" --dir-mode zip
else
  $KAGGLE datasets create -p "$BUNDLE" --dir-mode zip   # private by default
fi
