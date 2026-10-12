# What LLM Agreement Can and Cannot Do for Grammatical Error Correction

Code, prompts and data for the paper. Five LLMs correct the same learner texts, each correction is broken into edits, and every edit is stored with the models that proposed it. The analyses compare model agreement with human agreement on Chinese learner sentences (YACLC) and build correction targets for French learner texts without references (WIF).

## What is included

| Folder | Contents |
|---|---|
| `scripts/` | The full pipeline, numbered in the order it runs |
| `prompts/` | The correction prompts (Chinese and French, minimal and fluency) and the explanation prompt |
| `data/raw/` | The five models' answers for YACLC: 1,000 sentences, minimal and fluency (`yaclc/`), and a second run on 300 sentences (`yaclc_repeat/`) |
| `data/model_edits/` | The edit records of these answers |
| `config.yaml` | Models, settings and paths |

The corpora and their annotations are not included. Please obtain them from their sources (below) and follow their terms of use.

## Setup

```bash
conda env create -f environment.yml
conda activate gec-agreement
pip install --no-deps git+https://github.com/open-writing-evaluation/jp_errant_bea
python -c "import stanza; stanza.download('zh'); stanza.download('fr')"
```

## Data

- **YACLC.** Download `valid.jsonl` from the [YACLC repository](https://github.com/blcuicall/YACLC) and put it in `YACLC/valid.jsonl`. YACLC is for non-commercial research only.
- **WIF.** Download the corpus from [Språkbanken Text](https://doi.org/10.23695/kswj-db84) and unpack it so that the folder `franska-elevtexter/` is in the repository root. We do not redistribute the WIF texts or the model answers on them, so the WIF steps need new model answers (see below).

## Reproducing the YACLC results (no API calls)

```bash
bash run_all.sh
```

This prepares the data, extracts the edits, and runs all analyses, checks and figures. Results are written to `results/`. The edit records it writes to `data/edits/` contain the same model records as `data/model_edits/`. F0.5 scores split each correction into edits with jp-errant, like the references, and count an edit only if a reference has the same edit. `04_yaclc.py --scorer maxmatch` scores with MaxMatch instead.

## Generating model answers

Set `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `TOGETHER_API_KEY` and `MISTRAL_API_KEY`, then run `scripts/01_prepare.py` and:

```bash
python scripts/02_batch.py submit --set wif                        # GPT, Claude and Mistral, as batches
python scripts/02_batch.py collect --set wif --wait
python scripts/02_generate.py --set wif --models qwen,deepseek     # Qwen and DeepSeek, live
```

The same commands work for `--set yaclc` and `--set yaclc_repeat`. Answers that are already saved are not requested again. Afterwards, `run_all.sh` also runs the WIF analyses. [LanguageTool](https://languagetool.org) 6.8 (used in `05_wif.py`) needs Java 17 or later and is downloaded on first use.

## Data format

Each line of `data/raw/<set>/<model>__<objective>.jsonl` is one answer: the item ID (`Y` + YACLC sentence ID), the model and its settings, the prompt version, the raw reply and the parsed correction.

Each line of `data/model_edits/<set>.jsonl` is one correction with its edits. Every edit is `[start, end, original, correction, operation]`, plus a category (empty for Chinese) and, for a linked movement, `[origin start, origin end, destination]`. Positions count characters in the YACLC sentence. The operations are M (missing), R (replacement), U (unnecessary) and W (word order).
