#!/bin/zsh
# Poll a Kaggle notebook's run status and, when finished, fetch its log.
#   ./kaggle/kernel_status.sh rsna-knee-preprocess
cd "$(dirname "$0")/.."
K=.venv/bin/kaggle
REF="divyabasavraj25/${1:?kernel slug}"
$K kernels status "$REF"
