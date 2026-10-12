#!/bin/bash
# Everything after the model answers: edit records, analyses, checks and figures. No API calls.
# The WIF steps run only when WIF model answers are in data/raw/wif/ (see README).
set -e
models=(gpt claude qwen deepseek mistral)

python scripts/01_prepare.py
python scripts/03_edits.py --set yaclc
python scripts/03_edits.py --set yaclc_repeat
python scripts/03_edits.py --set yaclc --unit word

python scripts/04_yaclc.py
python scripts/08_repeats.py
python scripts/04_yaclc.py --scorer maxmatch --out results/checks/maxmatch
python scripts/04_yaclc.py --edits data/edits_word --no-scoring --out results/checks/word_level
python scripts/04_yaclc.py --strict --out results/checks/strict_parsing
for m in "${models[@]}"; do
  others=$(printf "%s\n" "${models[@]}" | grep -vx "$m" | paste -sd, -)
  python scripts/04_yaclc.py --models "$others" --out "results/checks/drop_$m"
done

if [ -d data/raw/wif ]; then
  python scripts/03_edits.py --set wif
  python scripts/05_wif.py
  python scripts/05_wif.py --strict --out results/checks/strict_parsing_wif
  python scripts/07_worked_example.py --dry-run
fi
python scripts/06_edit_records.py
python scripts/09_figures.py
