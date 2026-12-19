# Crisis VLM Replay

Research code for a time-ordered evaluation of vision–language model assistance for crisis-post classification. Authors: Nimmi Kunnath and B. Janet.

The repository contains the replay, model-training, routing, metric, and figure scripts, plus the event/fold split files used by the evaluation. The CrisisMMD and HumAID datasets and model weights are not included; obtain them from their respective sources and follow their terms.

## Setup

Python 3.11 or later is recommended. Install the dependencies:

```bash
pip install -r requirements.txt
```

Place the datasets and model weights in the paths below. Run scripts from `code/`; outputs are written under `data/` and `results/` beside that directory.

```text
data/crisismmd/CrisisMMD_v2.0/
data/crisismmd_splits/crisismmd_datasplit_all/
data/humaid/<event folders>/
models/siglip2/
models/roberta-large/
```

## Reproduction entry points

- `code/prepare_data.py`, `code/embed.py`, and `code/vlm_label.py` prepare inputs and model outputs.
- `code/replay.py <mmd|hum> <suite> all <seeds>` runs the hourly replay. Available suites are defined in that script.
- `code/rq5_crisismmd.py`, `code/rq5_humaid.py`, and related `code/rq5_*.py` scripts reproduce the fine-tuned-model, trust-rule, and routing analyses.
- `code/extract_metrics.py`, `code/make_tables.py`, and `code/make_figures.py` produce evaluation summaries and figures.

The `splits/` CSV files record event/fold assignments, replay-window membership, and nested-training relationships. `code/metrics.py` defines the shared evaluation measures.

## License

Code is released under the MIT License. The datasets and model weights retain their own licenses and terms; see `LICENSE`.
