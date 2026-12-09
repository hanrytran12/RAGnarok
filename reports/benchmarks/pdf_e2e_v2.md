# End-to-End Real Scientific PDF Benchmark (V2)

- **Index Fingerprint:** `6f1eb0c77802b6f6e6352b28be7b225cbca44dfb503e1d4b3ee83d525fab2963`
- **Collection:** `rag_baai_bge_m3_1024_structure_aware_6f1eb0c778`

| Paper | PyPDF Blocks | PyPDF (ms) | Docling Blocks | Sections | Tables | Captions | Chunks | Docling (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `lewis2020_rag.pdf` | 19 | 961.4 | 152 | 35 | 7 | 11 | 69 | 22247.6 |
| `vaswani2017_attention.pdf` | 15 | 1081.7 | 129 | 27 | 4 | 9 | 52 | 14481.5 |

## Scoped Hybrid + Cross-Encoder Retrieval Checks

| Paper | Ret (ms) | Rerank (ms) | Top Score | Citations Built |
|---|---:|---:|---:|---:|
| `2005.11401` | 96.19 | 826.72 | 0.99954 | 5 |
| `1706.03762` | 75.48 | 603.11 | 0.985043 | 5 |
