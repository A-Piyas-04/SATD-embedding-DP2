#!/usr/bin/env bash
# Downloads third-party inputs that are not included in the package.
set -e; cd "$(dirname "$0")/.."; mkdir -p 03_data/external tmp
for n in code_comments issues commit-messages pull-requests; do
  curl -sSfL -o "03_data/external/data-augmentation-$n.csv" "https://raw.githubusercontent.com/edisutoyo/satd-augmentation/main/data-augmentation-$n.csv"; done
curl -sSfL -o tmp/trf.whl https://github.com/explosion/spacy-models/releases/download/en_core_web_trf-3.8.0/en_core_web_trf-3.8.0-py3-none-any.whl
(cd tmp && unzip -q -o trf.whl)
python 04_code/00_convert_roberta.py tmp/en_core_web_trf/en_core_web_trf-3.8.0/transformer/model roberta
echo "Now run: export ROBERTA_DIR=$PWD/roberta"
