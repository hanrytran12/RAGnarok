# Query Rewriting Delta Evaluation (F11)

- Sampled Queries: `15`
- Mean Rewrite Latency: `1448.5` ms (P50=`1379.0` ms)
- Token Cost: prompt=`1896`, completion=`1303`

| Mode | Recall@5 | MRR@5 | nDCG@5 |
|---|---:|---:|---:|
| Baseline (No Rewrite) | 0.7269 | 0.7244 | 0.4840 |
| Single-Call Query Rewrite | 0.6496 | 0.5689 | 0.4216 |
