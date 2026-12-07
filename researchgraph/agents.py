"""Supervisor / subagent orchestration.

The supervisor plans and delegates; it has no data tools of its own. Each
subagent is a tool-calling ReAct agent whose tools are loaded from its own MCP
server. Every step is pushed onto an event stream so the UI can show the run live.

Model: any OpenAI-compatible chat endpoint. Default gpt-4o-mini; point
LLM_BASE_URL at a vLLM server to run a self-hosted (e.g. fine-tuned) model
with no code changes.
"""

from __future__ import annotations

import asyncio
import os
import time
from dataclasses import dataclass, field
from typing import Any, AsyncIterator

from langchain.agents import create_agent
from langchain_core.callbacks import get_usage_metadata_callback
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import StructuredTool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_openai import ChatOpenAI
from langgraph.errors import GraphRecursionError

from .mcp_servers import PORTS

LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")
# USD per 1M tokens (input, output), for the cost estimate shown in the UI
PRICES = {"gpt-4o-mini": (0.15, 0.60), "gpt-4.1-mini": (0.40, 1.60), "gpt-4.1-nano": (0.10, 0.40)}


def make_llm(max_tokens: int = 900) -> ChatOpenAI:
    return ChatOpenAI(
        model=LLM_MODEL,
        base_url=os.getenv("LLM_BASE_URL") or None,
        api_key=os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY"),
        temperature=0,
        max_tokens=max_tokens,
        timeout=60,
        max_retries=2,
    )


@dataclass(frozen=True)
class SubagentSpec:
    name: str
    server: str
    title: str
    blurb: str
    prompt: str


SUBAGENTS = [
    SubagentSpec(
        "arxiv_agent",
        "arxiv",
        "arXiv agent",
        "Discovers papers on arXiv (relevance or newest first).",
        """You are the arXiv discovery agent. Find the papers that best match the task using search_arxiv.
Use 1 to 3 searches with short keyword queries (3-6 words); refine if results are off-topic.
Keep the default sort='relevance'. Use sort='recent' ONLY if the task explicitly says recent, latest or new.
Report the most relevant 3-6 papers: [arXiv:ID] title (date): one line on why it is relevant.
Only report papers that appeared in your tool results. Never invent ids.""",
    ),
    SubagentSpec(
        "citation_agent",
        "scholar",
        "Citation agent",
        "Finds influential work with citation counts and venues (Semantic Scholar, OpenAlex fallback).",
        """You are the citation agent. Find influential, highly cited work using search_citations.
Use 1 or 2 searches with short keyword queries. Report 3-6 papers: title (year, venue), citation count,
and its [arXiv:ID] tag if it has one. Mention which source answered (first line of the tool output).
Only report what the tool returned. Never invent citation counts or ids.""",
    ),
    SubagentSpec(
        "library_agent",
        "library",
        "Library agent",
        "Ingests PDFs live and reads them with two-stage retrieval (Qdrant + cross-encoder).",
        """You are the library agent: you read full papers.
1. Call list_papers to see what is already ingested.
2. If the task names arXiv ids that are not ingested, call ingest_paper for each (at most 2; ingesting is slow).
3. Call search_papers with 1 to 3 focused queries (pass arxiv_ids to stay on the right papers).
4. Report findings as short bullet points. Every bullet ends with the exact [arXiv:ID p.N] tag copied
   from the passage it came from. Copy numbers exactly.
5. Be strict about relevance: if the papers or passages are not actually about what the task asks
   (e.g. a different method or paper), say so plainly instead of stretching them to fit.""",
    ),
]

SUPERVISOR_PROMPT = """You are the supervisor of a research-assistant team. You cannot search or read papers
yourself; you delegate to specialised agents and then write the final answer.

Agents:
- arxiv_agent: discovers papers on arXiv (use for "recent", "find papers on", topic exploration).
- citation_agent: influential / most-cited work with citation counts and venues.
- library_agent: reads full papers (ingests arXiv PDFs and retrieves passages). Use it for anything about what a
  paper actually says: methods, results, numbers, comparisons. Give it the arXiv ids to read.

Already in the library (library_agent can read these immediately, no ingestion needed):
{library}

Plan:
1. Decide which agents are needed. Only delegate in parallel when the tasks are truly independent.
2. To read a paper you first need its arXiv id. If the user gave it, or it is in the library above, go straight
   to library_agent. Otherwise discover first, WAIT for the report, pick the 1-2 ids that really match the
   question, and only then call library_agent with those ids. Never send papers to library_agent that you have
   not checked against the question.
3. Write the final answer only from the agents' reports. Cite every claim with the tags they gave:
   [arXiv:ID p.N] for passages from full text, [arXiv:ID] for search results. Never invent tags.
4. If the evidence is missing or weak, say so. Be concise: short paragraphs or bullets, under 250 words.
Give each agent at most one task per step: put everything for library_agent (all ids, all sub-questions) into a
single task. Read at most 3 papers per question. Delegate at most 4 times in total."""


@dataclass
class Event:
    kind: str  # delegate | tool_call | tool_result | report | answer | error
    agent: str
    data: dict[str, Any] = field(default_factory=dict)
    t: float = field(default_factory=time.perf_counter)


def _text(content: Any) -> str:
    """MCP tool results arrive as content blocks; flatten them to text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
    return str(content)


class ResearchTeam:
    """Loads MCP tools once and builds the subagents; run() handles one question."""

    def __init__(self):
        self.client = MultiServerMCPClient(
            {n: {"transport": "streamable_http", "url": f"http://127.0.0.1:{p}/mcp"} for n, p in PORTS.items()}
        )
        self.subagents: dict[str, Any] = {}
        self.raw_tools: dict[str, Any] = {}

    async def setup(self):
        llm = make_llm()
        for spec in SUBAGENTS:
            tools = await self.client.get_tools(server_name=spec.server)
            for t in tools:
                self.raw_tools[t.name] = t
            tools = [t for t in tools if t.name != "compare_retrieval"]  # UI-only tool
            self.subagents[spec.name] = create_agent(llm, tools, system_prompt=spec.prompt, name=spec.name)
        return self

    async def call_tool(self, name: str, **args) -> str:
        """Direct MCP tool call (used by the UI's retrieval lab, bypassing the agents)."""
        return _text(await self.raw_tools[name].ainvoke(args))

    def _delegate_tool(self, spec: SubagentSpec, emit) -> StructuredTool:
        agent = self.subagents[spec.name]

        async def delegate(task: str) -> str:
            emit(Event("delegate", spec.name, {"task": task}))
            report = ""
            try:
                async for update in agent.astream(
                    {"messages": [HumanMessage(task)]}, config={"recursion_limit": 10}, stream_mode="updates"
                ):
                    for node in update.values():
                        for m in (node or {}).get("messages", []):
                            if isinstance(m, AIMessage):
                                for c in m.tool_calls:
                                    emit(Event("tool_call", spec.name, {"tool": c["name"], "args": c["args"], "id": c["id"]}))
                                if not m.tool_calls:
                                    report = _text(m.content)
                            elif isinstance(m, ToolMessage):
                                emit(Event("tool_result", spec.name, {"tool": m.name, "id": m.tool_call_id, "content": _text(m.content)}))
            except GraphRecursionError:
                report = report or "Stopped: step limit reached before finishing."
            emit(Event("report", spec.name, {"content": report}))
            return report or "No findings."

        return StructuredTool.from_function(
            coroutine=delegate,
            name=spec.name,
            description=f"{spec.blurb} Pass a self-contained task description.",
        )

    async def run(self, question: str, history: list | None = None) -> AsyncIterator[Event]:
        """Streams events for one question. The last events are 'answer' then 'usage'."""
        queue: asyncio.Queue[Event | None] = asyncio.Queue()
        emit = queue.put_nowait
        library = await self.call_tool("list_papers")
        supervisor = create_agent(
            make_llm(),
            [self._delegate_tool(s, emit) for s in SUBAGENTS],
            system_prompt=SUPERVISOR_PROMPT.replace("{library}", library),
            name="supervisor",
        )
        messages = list(history or [])[-4:] + [HumanMessage(question)]
        t0 = time.perf_counter()

        async def work():
            try:
                with get_usage_metadata_callback() as usage:
                    out = await supervisor.ainvoke({"messages": messages}, config={"recursion_limit": 12})
                emit(Event("answer", "supervisor", {"content": _text(out["messages"][-1].content)}))
                tin = sum(u.get("input_tokens", 0) for u in usage.usage_metadata.values())
                tout = sum(u.get("output_tokens", 0) for u in usage.usage_metadata.values())
                pin, pout = PRICES.get(LLM_MODEL, (0.15, 0.60))
                emit(Event("usage", "supervisor", {
                    "input_tokens": tin, "output_tokens": tout,
                    "cost_usd": (tin * pin + tout * pout) / 1e6, "seconds": time.perf_counter() - t0,
                }))
            except GraphRecursionError:
                emit(Event("error", "supervisor", {"message": "Step limit reached. Try a narrower question."}))
            except Exception as e:  # keep the UI alive, show what failed
                emit(Event("error", "supervisor", {"message": f"{type(e).__name__}: {e}"}))
            finally:
                queue.put_nowait(None)

        task = asyncio.create_task(work())
        while (ev := await queue.get()) is not None:
            yield ev
        await task
