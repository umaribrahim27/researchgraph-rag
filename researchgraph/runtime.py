"""Process wiring shared by the app and the evals: start the three MCP servers as
subprocesses, wait until they answer, and run one question to completion."""

from __future__ import annotations

import asyncio
import atexit
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field

import httpx

from .agents import Event, ResearchTeam
from .judge import CitationReport, Verdict, citation_check, llm_judge
from .mcp_servers import PORTS

_procs: list[subprocess.Popen] = []


def start_mcp_servers(log_dir: str | None = None) -> None:
    """Idempotent: skips any server whose port already answers."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for name, port in PORTS.items():
        if _alive(port):
            continue
        out = open(os.path.join(log_dir, f"mcp_{name}.log"), "a") if log_dir else subprocess.DEVNULL
        _procs.append(
            subprocess.Popen([sys.executable, "-m", "researchgraph.mcp_servers", name], cwd=root, stdout=out, stderr=out)
        )
    deadline = time.time() + 60
    while not all(_alive(p) for p in PORTS.values()):
        if time.time() > deadline:
            raise RuntimeError("MCP servers did not start within 60 s")
        time.sleep(0.5)


def _alive(port: int) -> bool:
    try:
        httpx.get(f"http://127.0.0.1:{port}/mcp", timeout=1)
        return True  # any HTTP answer (even 4xx) means the server is up
    except httpx.HTTPError:
        return False


@atexit.register
def _stop():
    for p in _procs:
        p.terminate()


@dataclass
class RunResult:
    question: str
    answer: str = ""
    error: str | None = None
    events: list[Event] = field(default_factory=list)
    usage: dict = field(default_factory=dict)
    citations: CitationReport | None = None
    verdict: Verdict | None = None

    @property
    def agents_called(self) -> list[str]:
        return list(dict.fromkeys(e.agent for e in self.events if e.kind == "delegate"))

    @property
    def tools_called(self) -> list[str]:
        return [e.data["tool"] for e in self.events if e.kind == "tool_call"]

    @property
    def tool_outputs(self) -> list[str]:
        return [e.data["content"] for e in self.events if e.kind == "tool_result"]


async def wait_for_library(team: ResearchTeam, n: int, timeout: float = 120) -> str:
    """Waits until the library server has finished preloading n papers."""
    deadline = time.time() + timeout
    while True:
        listing = await team.call_tool("list_papers")
        if listing.count("[arXiv:") >= n or time.time() > deadline:
            return listing
        await asyncio.sleep(2)


async def run_and_judge(team: ResearchTeam, question: str, history: list | None = None, judge: bool = True) -> RunResult:
    res = RunResult(question)
    async for ev in team.run(question, history):
        res.events.append(ev)
        if ev.kind == "answer":
            res.answer = ev.data["content"]
        elif ev.kind == "usage":
            res.usage = ev.data
        elif ev.kind == "error":
            res.error = ev.data["message"]
    if res.answer:
        res.citations = citation_check(res.answer, res.tool_outputs)
        if judge:
            res.verdict = await asyncio.to_thread(llm_judge, question, res.answer, res.tool_outputs)
    return res
