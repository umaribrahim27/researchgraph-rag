"""ResearchGraph: web server for the project page and its live run.

  /               the project page (web/)
  /api/scenarios  the curated questions the live run can play
  /api/run?id=..  Server-Sent Events: every step of a live run, then the judge's verdict
  /gradio         a minimal Gradio app (the Space runs on Gradio's ZeroGPU runtime)

Entry point for Hugging Face Spaces and for `python app.py` locally (http://127.0.0.1:7860).
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

import gradio as gr  # noqa: E402
import uvicorn  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from fastapi.responses import JSONResponse, StreamingResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402

from researchgraph.agents import LLM_MODEL, ResearchTeam  # noqa: E402
from researchgraph.judge import JUDGE_MODEL, citation_check, llm_judge  # noqa: E402
from researchgraph.runtime import start_mcp_servers  # noqa: E402

# Free Gradio Spaces run on ZeroGPU hardware, which expects at least one @spaces.GPU function at startup.
# This app needs no GPU (models are called over an API), so this placeholder is never called.
try:
    import spaces

    @spaces.GPU
    def _zerogpu_placeholder():
        return None
except Exception:  # not on Spaces / package absent
    pass

# The live run only plays curated questions: visitors watch the pipeline, they don't type.
SCENARIOS = {
    "spiqa": {
        "question": "How well do current models answer questions about figures and tables in scientific papers, according to SPIQA?",
        "why": "SPIQA is one of the datasets the original reader was fine-tuned on. Here the public version finds it, reads it live and reports what it found.",
    },
    "rag": {
        "question": "How does the original RAG paper (arXiv 2005.11401) train its retriever and generator together?",
        "why": "A paper that is already in the library, so the run goes straight to two-stage retrieval and the reader.",
    },
    "cited": {
        "question": "What is the most cited paper on LoRA, and which weight matrices does it adapt?",
        "why": "Citation search first, then the PDF ingestion agent reads the paper it found.",
    },
}
MAX_CONCURRENT_RUNS = int(os.getenv("MAX_CONCURRENT_RUNS", "3"))
_runs = asyncio.Semaphore(MAX_CONCURRENT_RUNS)
TEAM: ResearchTeam | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global TEAM
    await asyncio.to_thread(start_mcp_servers)
    TEAM = await ResearchTeam().setup()
    yield


api = FastAPI(title="ResearchGraph", lifespan=lifespan, docs_url=None, redoc_url=None)


def sse(kind: str, data: dict, t: float = 0.0, agent: str = "") -> str:
    return f"data: {json.dumps({'kind': kind, 'agent': agent, 't': round(t, 2), 'data': data}, default=str)}\n\n"


@api.get("/api/scenarios")
async def scenarios():
    return {"model": LLM_MODEL, "judge": JUDGE_MODEL, "scenarios": [{"id": k, **v} for k, v in SCENARIOS.items()]}


@api.get("/api/health")
async def health():
    return {"ok": TEAM is not None}


@api.get("/api/run")
async def run(id: str = "spiqa"):
    scenario = SCENARIOS.get(id)
    if scenario is None:
        return JSONResponse({"error": "unknown scenario"}, status_code=404)

    async def stream():
        if _runs.locked():
            yield sse("busy", {"message": "A few runs are already in progress. Try again in a minute."})
            return
        async with _runs:
            t0 = time.perf_counter()
            answer, outputs = "", []
            yield ": connected\n\n"
            async for ev in TEAM.run(scenario["question"]):
                if ev.kind == "tool_result":
                    outputs.append(ev.data["content"])
                if ev.kind == "answer":
                    answer = ev.data["content"]
                yield sse(ev.kind, ev.data, ev.t - t0, ev.agent)
            if answer:
                yield sse("judge_start", {"model": JUDGE_MODEL}, time.perf_counter() - t0, "judge")
                cit = citation_check(answer, outputs)
                verdict = None
                try:
                    verdict = await asyncio.to_thread(llm_judge, scenario["question"], answer, outputs)
                except Exception as e:  # the run is still worth showing without a judge score
                    yield sse("judge_error", {"message": type(e).__name__}, time.perf_counter() - t0, "judge")
                yield sse("judge", {
                    "model": JUDGE_MODEL,
                    "citations": {"cited": cit.cited, "verified": cit.verified, "unverified": cit.unverified},
                    "verdict": verdict.model_dump() if verdict else None,
                }, time.perf_counter() - t0, "judge")
            yield sse("done", {"seconds": round(time.perf_counter() - t0, 1)}, time.perf_counter() - t0)

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# A minimal Gradio app keeps the Space on Gradio's runtime; the real UI is the page at /.
with gr.Blocks(title="ResearchGraph") as stub:
    gr.Markdown("ResearchGraph runs at the [main page](/).")

app = gr.mount_gradio_app(api, stub, path="/gradio", ssr_mode=False)  # Spaces enables SSR, whose Node server would take port 7860
app.mount("/", StaticFiles(directory=ROOT / "web", html=True), name="web")

def _port_owner(port: int) -> str:
    """Debug helper for Spaces: which process is listening on `port` (Linux /proc only)."""
    try:
        inodes = set()
        for f in ("/proc/net/tcp", "/proc/net/tcp6"):
            for line in open(f).read().splitlines()[1:]:
                parts = line.split()
                if int(parts[1].split(":")[1], 16) == port and parts[3] == "0A":
                    inodes.add(parts[9])
        owners = []
        for pid in filter(str.isdigit, os.listdir("/proc")):
            try:
                for fd in os.listdir(f"/proc/{pid}/fd"):
                    link = os.readlink(f"/proc/{pid}/fd/{fd}")
                    if any(link == f"socket:[{i}]" for i in inodes):
                        owners.append(f"{pid}: {open(f'/proc/{pid}/cmdline').read().replace(chr(0), ' ')}")
            except OSError:
                continue
        return "; ".join(owners) or ("listening, owner unknown" if inodes else "free")
    except Exception as e:  # not Linux
        return f"n/a ({type(e).__name__})"


if __name__ == "__main__":
    port = int(os.getenv("PORT", os.getenv("GRADIO_SERVER_PORT", "7860")))
    print(f"[startup] port {port}: {_port_owner(port)} | env PORT={os.getenv('PORT')} "
          f"GRADIO_SERVER_PORT={os.getenv('GRADIO_SERVER_PORT')}", flush=True)
    uvicorn.run(app, host=os.getenv("GRADIO_SERVER_NAME", "127.0.0.1"), port=port)
