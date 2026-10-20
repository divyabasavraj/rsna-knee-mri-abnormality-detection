#!/bin/zsh
# Independent watcher: pops a macOS notification (and speaks) when the data pipeline finishes or fails.
cd "$(dirname "$0")/.."
until grep -qE "ALL DONE|Traceback|Error" data/raw/pipeline.log 2>/dev/null; do sleep 60; done
if grep -q "ALL DONE" data/raw/pipeline.log; then
  msg="RSNA data ready: $(grep -o '[0-9]* studies preprocessed' data/raw/pipeline.log). Next: train.py"
else
  msg="RSNA data pipeline hit an error - check data/raw/pipeline.log"
fi
osascript -e "display notification \"$msg\" with title \"RSNA knee project\" sound name \"Glass\""
say "RSNA data pipeline finished"
