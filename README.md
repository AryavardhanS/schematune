# SchemaTune — Parameter-efficient LLM fine-tuning for Text-to-SQL

SchemaTune is a CPU-first training and evaluation system for schema-constrained SQLite query generation. It trains adapters on a public, real dataset using PyTorch, Hugging Face Transformers and PEFT rather than calling a proprietary inference API. It is independent of FinSight and SentinelOps.

## Architecture

```mermaid
flowchart LR
 A[WikiSQL train / dev / test] --> B[Canonical schema and SQL serializer]
 B --> C[Chat formatting + completion mask]
 C --> D[Qwen 2.5 0.5B + LoRA]
 D --> E[AdamW, gradient accumulation, cosine LR]
 E --> F[Adapter and optimizer checkpoint]
 D --> G[MLflow / TensorBoard]
 F --> H[Greedy inference on held-out tables]
 H --> I[Read-only SQLite execution]
 I --> J[Paired accuracy, errors, latency]
```

### Why this project is about model training

- Causal supervised fine-tuning with ignored prompt/padding labels and a compact output projection (numerically tested against standard full-vocabulary NLL).
- PEFT adapters on attention q/v projections; configurable rank, scaling, learning rate, last decoder layers, microbatch and accumulation. Full fine-tuning support for compact causal decoder models.
- Token-weighted validation loss, gradient clipping, cosine LR with warmup, deterministic sample IDs, reproducible seeds, saved optimizer/scheduler checkpoint.
- MLflow experiment parameters and metrics plus TensorBoard.
- Paired evaluation of base, few-shot, and adapter weights on unseen official test tables. Safe SQLite execution checks actual answer rows; SQL validity, exact normalized string, latency, and structured failure categories are separate metrics.

## Data and model

- [WikiSQL](https://github.com/salesforce/WikiSQL): 80,654 official questions (56,355 train, 8,421 dev, 15,878 test). Verified SHA-256 in `evaluation/data_manifest.json`; no overlapping table IDs.
- Source: `Qwen/Qwen2.5-0.5B-Instruct` revision `7ae557604adf67be50417f59c2c2f167def9a775` (Apache-2.0).
- WikiSQL is BSD-3-Clause. See [dataset license](docs/WikiSQL-LICENSE.txt). Dataset raw archives and base model weights are deliberately not committed. The evaluation uses a canonical single-table schema (c0, c1, ... mapping to real headers), not the official WikiSQL leaderboard score.
- Model release and experiment limitations: [model card](docs/MODEL_CARD.md).

## Install

Python 3.10–3.12 recommended. No GPU or paid API key required.

```bash
python -m venv .venv
# On Linux/macOS:
source .venv/bin/activate
# For CPU on Linux: install matching official CPU wheel first.
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[train,web,hf]"
python -m schematune.cli download --data data/wikisql
python -m schematune.cli manifest --data data/wikisql
python -m unittest discover -s tests -v
```

On Windows activate with `.venv\Scripts\activate`. For CUDA use PyTorch's supported CUDA wheel and `--device cuda --dtype bfloat16` on compatible hardware. Install from ordinary package registries only.

## Reproduce the CPU pilot

```bash
python -m schematune.cli train --data data/wikisql --output runs/qwen-r8 --rank 8 --alpha 16 --last-layers 4 --train-n 64 --dev-n 4 --steps 16 --accumulation 4 --checkpoint-every 4 --lr 0.001
python -m schematune.cli evaluate --data data/wikisql --output runs/base.json --limit 12 --seed 123 --max-new-tokens 56
python -m schematune.cli evaluate --data data/wikisql --output runs/fewshot.json --few-shot --limit 12 --seed 123 --max-new-tokens 56
python -m schematune.cli evaluate --data data/wikisql --output runs/tuned.json --adapter runs/qwen-r8/adapter --limit 12 --seed 123 --max-new-tokens 56
python -m schematune.cli compare runs/base.json runs/fewshot.json runs/tuned.json
```

Resume interrupted adapter training with the same arguments plus `--resume`. Resume evaluation similarly. The training loop saves the original sample IDs and configuration, optimizer and scheduler state, supervised token count, peak RSS, timing, and per-step dev measurements. Use a new output directory for a distinct experiment. `configs/gpu-study.json` documents an unrun larger study, not evidence of GPU results. Select hyperparameters using **development data only**, then evaluate once on held-out test data.

```bash
pip install mlflow==2.22.0  # optional UI; tracking uses mlflow-skinny
mlflow ui --backend-store-uri runs/qwen-r8/mlruns
tensorboard --logdir runs/qwen-r8/tensorboard
```

## Local inference API

```bash
export SCHEMATUNE_ADAPTER=runs/qwen-r8/adapter
uvicorn schematune.api:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/docs`. Example request to POST /translate:

```json
{"question":"What is the highest score?","headers":["Team","Score"],"types":["text","real"],"rows":[["Tigers",12],["Lions",18]]}
```

The optional rows are evaluated in a fresh in-memory SQLite database, not against a user's persistent database. Generated SQL is untrusted until validated. API is local-only by design; use authentication, resource limits and TLS before hosting. Docker configuration is included.

For an authorized Hugging Face account, upload only the adapter (not private training data or optimizer state):
```bash
huggingface-cli login
huggingface-cli upload YOUR_HF_USERNAME/schematune-qwen-lora runs/qwen-r8/adapter . --repo-type model
```

## Evaluation and limitations

See [evaluation protocol](evaluation/README.md). This is a small CPU pilot, not a complete WikiSQL/Spider benchmark. The base may have encountered WikiSQL in pretraining, so table-ID disjointness guards only the supervised project's split. The read-only evaluator treats invalid predictions as incorrect and reports unexecutable gold separately. No general multi-table SQL ability is claimed. The dataset is single-table; joins and nested queries are **not measured**. Training/inference results are published only after real runs complete.

## License

Project code MIT; WikiSQL BSD-3-Clause; pretrained model Apache-2.0. The project does not include raw external datasets or the pretrained model weights.
