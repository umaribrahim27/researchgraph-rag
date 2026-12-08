# Eval results

Agent model: `gpt-4o-mini` · judge: `gpt-4.1-mini` · embeddings: `text-embedding-3-small` · reranker: `Xenova/ms-marco-MiniLM-L-6-v2` · run 2026-12-08

## Retrieval: dense-only vs two-stage (60 questions over 3 papers)

| | Recall@1 | Recall@3 | Recall@5 | Precision@1 | Precision@3 | Precision@5 | MRR | latency |
|---|---|---|---|---|---|---|---|---|
| Dense only (top-5) | 0.57 | 0.78 | 0.92 | 0.85 | 0.54 | 0.45 | 0.70 | 241 ms |
| Dense top-20 → cross-encoder → top-5 | 0.73 | 0.88 | 0.95 | 0.93 | 0.64 | 0.53 | 0.81 | 1026 ms |

Recall@K: the passage the question was written from is in the top K. Precision@K: share of the top K that an LLM labeller marked relevant. Questions are LLM-generated from the passages, which favours lexical overlap; treat the numbers as a relative comparison.

## Agent (12 cases)

| Metric | Value |
|---|---|
| Routing: required agents called | 100% |
| Routing: exact agent set | 75% |
| Key facts mentioned | 6/6 |
| Citations verified against tool outputs | 27/27 |
| LLM judge: answer quality (1-5) | 5 |
| LLM judge: faithfulness (1-5) | 4.82 |
| LLM judge: citation accuracy (1-5) | 5 |
| Latency, mean / median | 24.2 s / 18.3 s |
| Cost per question (mean) | $0.0021 |
| Errors | 0 |

<details><summary>Per case</summary>

| case | agents called | expected | cites ok | judge q/f/c | s |
|---|---|---|---|---|---|
| discover-recent | arxiv_agent, library_agent | arxiv_agent | 2/2 | 5/5/5 | 41.3 |
| discover-radar | arxiv_agent | arxiv_agent | 0/0 | 5/5/5 | 14.6 |
| discover-moe | arxiv_agent, library_agent | arxiv_agent | 3/3 | 5/5/5 | 40.2 |
| cited-gnn | citation_agent | citation_agent | 4/4 | 5/5/5 | 17.1 |
| read-react-benchmarks | library_agent | library_agent | 1/1 | 5/5/5 | 13.3 |
| read-selfrag-tokens | library_agent | library_agent | 1/1 | 5/5/5 | 18.2 |
| read-rag-seq-token | library_agent | library_agent | 3/3 | 5/3/5 | 18.4 |
| compare-rag-selfrag | library_agent | library_agent | 5/5 | 5/5/5 | 27.0 |
| ingest-transformer | library_agent | library_agent | 1/1 | 5/5/5 | 17.6 |
| cited-then-read-lora | citation_agent, library_agent | citation_agent, library_agent | 4/4 | 5/5/5 | 29.5 |
| cited-then-read-simclr | arxiv_agent, citation_agent, library_agent | citation_agent, library_agent | 3/3 | 5/5/5 | 52.0 |
| out-of-scope | — | — | 0/0 | 4/3/3 | 0.9 |

</details>
