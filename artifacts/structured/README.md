---
license: apache-2.0
base_model: google/bert_uncased_L-2_H-128_A-2
tags:
- text-to-sql
- pytorch
- cpu
- constrained-decoding
---

# SchemaTune v0.2 — structured BERT-Tiny fine-tuning

Custom multi-task text-to-SQL model: last encoder layer and task heads trained on 5,000 distinct WikiSQL training tables. The pretrained model is pinned to revision `30b0a37ccaaa32f332884b96992754e246e48c5f`. WikiSQL is BSD-3-Clause; base model Apache-2.0. The 4,454,512-parameter network trains 283,376 parameters (6.36%). Learned deltas/heads only; base is retrieved from its official source.

**Independent final holdout:** 368/500 correct execution, 500/500 executable SQL. A previous 500 distinct test tables yielded 369/500 correct. The heuristic and frozen baselines are documented in the repository. Exact test table IDs, all predictions, gold SQL, quantization measurements, and reproducible code are published.

Use the [SchemaTune GitHub repository](https://github.com/AryavardhanS/schematune) and install its train extras. This is not a standard PEFT adapter; load with the custom architecture:

```python
from schematune.structured import load_model, predict
m, tok = load_model(weights="best.safetensors", mode="last")
sql = predict(m, tok, "What is the highest score?", ["Team", "Score"],
              ["text", "real"], [["Lions",18],["Tigers",12]])
print(sql)
```

`frozen.safetensors` contains the frozen-encoder head-only baseline; `alternate.safetensors` is the two-epoch lower-LR checkpoint (compute-bounded incomplete sweep). `best.safetensors` is selected strictly using development execution. See manifest for hashes. The model requires table rows for value linking. It supports canonical, single-table WikiSQL-style questions; not arbitrary SQL, joins, nested queries or production database execution. Accuracy measured on sampled benchmark tables, not the official leaderboard.
