# SchemaTune — Parameter-efficient LLM fine-tuning for Text-to-SQL

SchemaTune is a CPU-first training and evaluation system for schema-constrained SQLite query generation. It trains adapters on a public, real dataset using PyTorch, Hugging Face Transformers and PEFT rather than calling a proprietary inference API. It is independent of FinSight and SentinelOps.

## Measured CPU training results (v0.1)

| Measured quantity | Result |
|---|---:|
| Public dataset questions (official splits) | 80,654 |
| Qwen base parameters | 494,032,768 |
| Qwen LoRA trainable parameters | 90,112 (0.01824% including adapter parameters) |
| Qwen optimizer updates / training examples | 16 / 64 |
| Qwen held-out development loss (4 unique tables) | 1.21495 → 0.50798 (58.19% relative reduction) |
| Qwen peak process RSS | 3,276.92 MiB |
| Qwen elapsed training (includes initialization / validation) | 703.05 s |
| Serialized Qwen adapter | 362,544 bytes |
| Unit tests | 25 passed, including actual causal-loss gradient equivalence |
| Reference SQL execution audit | 192 / 192 sampled annotations executed |

The **actual learned adapter** is in [artifacts/](artifacts/); [training trace](evaluation/qwen_training.json), [MLflow metrics](evaluation/mlflow_metrics.json), [TensorBoard event](evaluation/tensorboard.tfevents), and [SHA-256 manifest](artifacts/manifest.json). The development loss is teacher-forced token NLL, not answer accuracy. A tiny four-table development set does not establish generalization.

### Held-out execution evaluation

The paired runs below use 12 distinct WikiSQL test tables with the same seed, model revision and generation budget. All 12 gold queries executed successfully.

| Inference method | Correct SQL execution | Valid SQL | Mean generation latency |
|---|---:|---:|---:|
| Pretrained zero-shot | 0/12 | 0/12 | 26.54 s |
| Trained LoRA adapter | 0/12 | 0/12 | 29.46 s |

[Zero-shot cases](evaluation/qwen-zero.json), [adapter cases](evaluation/qwen-tuned.json), [paired metrics](evaluation/qwen-comparison.json). The trained model often generated nonexistent table or column identifiers: **the loss improvement did not translate into execution accuracy**. This is a negative but informative result, and is not a production-ready SQL generator. A two-example few-shot baseline is implemented in the evaluation CLI; inspect any separately published results in [evaluation/](evaluation/). Future work: train on more diverse tables, tune on the development split, and apply schema-aware constrained decoding.

The local FastAPI smoke check also passed health, numeric execution, unsafe write rejection and invalid schema validation with a mocked generator. The actual model was used in the CLI generation benchmarks; the HTTP smoke test is not an end-to-end LLM quality claim.

### Compact-model LoRA and full-tuning comparison

Separate matched CPU feasibility study with SmolLM2-135M-Instruct (Apache-2.0, revision 12fd25f77366fa6b3b4b768ec3050bf629380bac). Each trial uses the same 8 distinct training tables, 2 dev tables, 2 optimizer updates, 216 supervised tokens, and same batch geometry.

| Method | Learning rate | Trainable params | Final dev NLL | Peak RSS (MiB) |
|---|---:|---:|---:|---:|
| LoRA r4 | 0.001 | 30,720 | 1.93135 | 1,190.67 |
| LoRA r8 | 0.001 | 61,440 | 1.92341 | 1,190.39 |
| LoRA r8 | 0.0003 | 61,440 | 1.93502 | 1,190.30 |
| Full fine-tuning | 0.0001 | 134,515,008 | 0.72987 | 3,514.90 |

Shared initial dev loss: 1.93959. The full-tuned model had lower dev loss in this tiny pilot, while the rank-8 LoRA process used about 66% less peak RSS. This is a **feasibility / memory study**, not a statistically meaningful ranking; full training uses a different LR and only two updates. [Raw study logs](evaluation/compact_study.json), [study config](configs/compact-study.json).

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
export SCHEMATUNE_ADAPTER=artifacts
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
huggingface-cli upload YOUR_HF_USERNAME/schematune-qwen-lora artifacts . --repo-type model
```

## Evaluation and limitations

See [evaluation protocol](evaluation/README.md). This is a small CPU pilot, not a complete WikiSQL/Spider benchmark. SmolLM2 study results are reported independently from Qwen. The base may have encountered WikiSQL in pretraining, so table-ID disjointness guards only the supervised project's split. The read-only evaluator treats invalid predictions as incorrect and reports unexecutable gold separately. No general multi-table SQL ability is claimed. The dataset is single-table; joins and nested queries are **not measured**. Published results are small real runs; any incomplete evaluation is explicitly labeled.

## License

Project code MIT; WikiSQL BSD-3-Clause; pretrained model Apache-2.0. The project does not include raw external datasets or the pretrained model weights.
