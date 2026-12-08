# basic_idea: the first version (kept for history)

The starting point of this repo, before the ResearchGraph rebuild: a LangGraph pipeline over your own PDFs, with
intent routing (direct answer, summary, comparison, source listing), conversation memory and a local Chroma store.
It is not used by the live demo.

```bash
cd basic_idea
pip install -r requirements.txt
cp ../.env .env        # needs OPENAI_API_KEY
mkdir -p data          # put your PDFs here
python ingest.py       # chunk, embed and store the PDFs in vector_db/
python main.py         # ask questions; type "quit" to exit
```

The workflow graph is in [`research_agent_graph.mmd`](research_agent_graph.mmd).
