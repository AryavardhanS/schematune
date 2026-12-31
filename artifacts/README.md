---
license: apache-2.0
base_model: Qwen/Qwen2.5-0.5B-Instruct
pipeline_tag: text-generation
library_name: peft
tags:
- text-to-sql
- lora
- parameter-efficient-fine-tuning
- cpu
---

# SchemaTune model card

**Base:** Qwen/Qwen2.5-0.5B-Instruct, revision 7ae557604adf67be50417f59c2c2f167def9a775 (Apache-2.0).
**Task:** generate canonicalized single-table SQLite SELECT statements from column names and a natural-language question.
**Data:** WikiSQL from Salesforce Research, BSD-3-Clause. Dataset checksum and official split metadata in evaluation/data_manifest.json. Do not use private DB data for training without authorization.
**Method:** supervised completion-only causal LM training with LoRA on q_proj/v_proj, configurable last layers and rank. No quantization for training.
**Use:** local educational/research demonstration. Requires independent validation on real schemas. Does not support multi-table joins, unrestricted SQL, or production database access.
**Limitations:** tiny pilot, possible invalid SQL and hallucinated columns, accidental matching empty results, unfamiliar proper names, distribution shift, and known benchmark contamination risk in pretrained weights. WikiSQL uses single-table questions; performance does not establish Spider multi-table ability.
**Safety:** inference may generate arbitrary strings; only execute through the isolated sandbox. Never connect generated SQL directly to a production database.
**Measured pilot:** 64 training examples, 16 optimizer updates, 90,112 trainable parameters, 1.21495 → 0.50798 development completion NLL on 4 unique tables. On 12 unseen WikiSQL test tables, both base and adapter attained 0/12 correct execution and 0/12 valid SQL. This adapter is a research prototype, not a validated SQL engine. See the accompanying evaluation files.

**Reproduction:** see README, config and evaluation files. Resume exactly the same settings; adapters are portable with the pinned base revision.
