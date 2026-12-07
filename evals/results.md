# Eval results

Agent model: `gpt-4o-mini` · judge: `gpt-4.1-mini` · embeddings: `text-embedding-3-small` · reranker: `Xenova/ms-marco-MiniLM-L-6-v2` · run 2026-12-07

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
| Citations verified against tool outputs | 38/38 |
| LLM judge: answer quality (1-5) | 5 |
| LLM judge: faithfulness (1-5) | 5 |
| LLM judge: citation accuracy (1-5) | 5 |
| Latency, mean / median | 20.4 s / 17.4 s |
| Cost per question (mean) | $0.0014 |
| Errors | 0 |

<details><summary>Per case</summary>

| case | agents called | expected | cites ok | judge q/f/c | s |
|---|---|---|---|---|---|
| discover-recent | arxiv_agent, library_agent | arxiv_agent | 7/7 | 5/5/5 | 32.6 |
| discover-radar | arxiv_agent | arxiv_agent | 5/5 | 5/5/5 | 16.2 |
| discover-moe | arxiv_agent | arxiv_agent | 5/5 | 5/5/5 | 12.3 |
| cited-gnn | citation_agent | citation_agent | 1/1 | 5/5/5 | 18.6 |
| read-react-benchmarks | library_agent | library_agent | 1/1 | 5/5/5 | 9.2 |
| read-selfrag-tokens | library_agent | library_agent | 2/2 | 5/5/5 | 12.1 |
| read-rag-seq-token | citation_agent, library_agent | library_agent | 4/4 | 5/5/5 | 34.3 |
| compare-rag-selfrag | library_agent | library_agent | 5/5 | 5/5/5 | 25.5 |
| ingest-transformer | library_agent | library_agent | 1/1 | 5/5/5 | 12.5 |
| cited-then-read-lora | citation_agent, library_agent | citation_agent, library_agent | 2/2 | 5/5/5 | 37.5 |
| cited-then-read-simclr | arxiv_agent, citation_agent, library_agent | citation_agent, library_agent | 5/5 | 5/5/5 | 33.8 |
| out-of-scope | — | — | 0/0 | 5/3/3 | 0.7 |

</details>
