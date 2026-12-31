# Evaluation protocol

- Official WikiSQL table-disjoint split. No test questions, gold SQL or rows enter training prompts. Test rows are accessed only by the local evaluator.
- Sample distinct table IDs with a seeded shuffle, using the original row indices as stable IDs. Training uses seed 42; development 43; held-out tests 123. Limit and sampling unit are recorded.
- Prompt maps real column headers to canonical c0, c1, ... and uses a single table named data. SQL labels are generated from the original structured WikiSQL annotations. Therefore this is a **canonicalized WikiSQL execution pilot**, not the official leaderboard metric. The original question text and table values are preserved.
- Supervised tokens: assistant answer and chat ending. All prompt/padding labels are -100. No truncated examples are used.
- Execution: fresh in-memory SQLite per source table, query-only plus a strict authorizer, one bounded SELECT, row/time limits. Compare unordered multisets of normalized rows, retaining duplicates. Text is case-folded; float values rounded to six decimals. Invalid predictions count as incorrect; invalid gold is reported and excluded. Correct empty results are tracked separately so accidental equivalence is visible.
- Zero-shot, two fixed synthetic few-shot examples, and trained model use identical test IDs and token budgets. The latter two demonstrations are never selected from the evaluation dataset. Generation is greedy. Comparisons fail on mismatched IDs, model, dtype, token limit or incomplete runs.
- Development loss is the token-weighted completion NLL. Train loss is the average of microbatch losses. A small difference in loss is not proof of improved execution accuracy. A pilot is not an official full-test score.
- The hardware is CPU-only. Latency and RSS are measured on this shared host, not normalized inference throughput or GPU utilization. Peak RSS includes Python and libraries.
- Full fine-tuning is supported for compact decoder models (subject to RAM); the benchmark is not intended to compare distinct model families as equivalent.
- Model weights and raw dataset are not embedded. Public artifact adapters, if present, include only learned LoRA deltas. The base model's original license and WikiSQL's license apply separately.

Reproducibility: use the provided data hash, exact model revision, method settings, recorded IDs, and run results. Report all runs, including failures. No model claims are based on synthetic metrics.
