#!/bin/zsh
# Upload trained model weights as a private Kaggle dataset, so the infer notebook reads
# fixed, known-good models instead of "whatever the latest training run produced".
#   ./kaggle/push_models_dataset.sh          # first time: creates the dataset
#   ./kaggle/push_models_dataset.sh update   # afterwards: uploads a new version
# Appears in notebooks at /kaggle/input/.../rsna-knee-models/models/<run>/fold*.pt
# To add a new run later: copy its folder into MODEL_RUNS below, then run with "update".
set -e
cd "$(dirname "$0")/.."
KAGGLE=.venv/bin/kaggle
BUNDLE=kaggle/models_dataset

# local folder -> run name inside the dataset
typeset -A MODEL_RUNS
MODEL_RUNS=(
  models/kaggle_resnet18_e10_4fold/models/resnet18_e10  resnet18_e10   # LB 0.874
  models/convnext_tiny_4fold  convnext_tiny_4fold   # fold0 from train v7 (10 ep), folds 1-3 from v8 (6 ep); OOF 0.846
  models/kaggle_train_v13/models/efficientnet_b0_lr0.0002_e5  efficientnet_b0_4fold   # train v13 (5 ep, 256 px); OOF 0.831, blends with convnext to 0.857
  models/kaggle_train_v15/models/convnext_tiny_lr5e-05_e5_s7  convnext_tiny_s7_4fold   # train v15 (5 ep, 256 px, seed 7; folds 1+3 retried with seed 9); OOF 0.843
)

rm -rf "$BUNDLE" && mkdir -p "$BUNDLE/models"
for src run in ${(kv)MODEL_RUNS}; do
  mkdir -p "$BUNDLE/models/$run"
  cp "$src"/fold*.pt "$src"/args.json "$src"/oof_fold*.csv "$BUNDLE/models/$run/"
done
cat > "$BUNDLE/dataset-metadata.json" <<'JSON'
{
  "title": "RSNA Knee Models",
  "id": "divyabasavraj25/rsna-knee-models",
  "licenses": [{"name": "CC0-1.0"}]
}
JSON

echo "bundle contents:"; find "$BUNDLE" -type f | sort | xargs ls -la | awk '{print "  " $5 "\t" $9}'
if [[ "$1" == "update" ]]; then
  $KAGGLE datasets version -p "$BUNDLE" -m "models update $(date +%Y-%m-%d_%H:%M)" --dir-mode zip
else
  $KAGGLE datasets create -p "$BUNDLE" --dir-mode zip   # private by default
fi
