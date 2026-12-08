"""Supervisor / subagent orchestration, plus a two-pass reader.

  supervisor  plans and delegates; no data tools of its own; ends with a brief for the reader
  subagents   tool-calling ReAct agents; their tools are loaded from their own MCP servers
  reader      pass 1 extracts evidence per paper (in parallel), pass 2 writes the cited answer

Every step is pushed onto an event stream so the UI can show the run live. Tool results
carry request metadata (URL, latency, source, ranks) as a LangChain artifact: the UI gets it,
the model never sees it.

Model: any OpenAI-compatible chat endpoint. Default gpt-4o-mini; point LLM_BASE_URL at a
vLLM server to run a self-hosted (e.g. fine-tuned) model with no code changes.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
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

from .mcp_servers import META_PREFIX, PORTS, PRELOAD

LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")
READER_MODEL = os.getenv("READER_MODEL", LLM_MODEL)
# USD per 1M tokens (input, output), for the cost estimate shown in the UI
PRICES = {"gpt-4o-mini": (0.15, 0.60), "gpt-4.1-mini": (0.40, 1.60), "gpt-4.1-nano": (0.10, 0.40)}


def make_llm(max_tokens: int = 900, model: str | None = None) -> ChatOpenAI:
    return ChatOpenAI(
        model=model or LLM_MODEL,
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
        "Semantic Scholar agent",
        "Finds influential work with citation counts and venues (Semantic Scholar, OpenAlex fallback).",
        """You are the citation agent. Find influential, highly cited work using search_citations.
Use 1 or 2 searches with short keyword queries. Report 3-6 papers: title (year, venue), citation count,
and its [arXiv:ID] tag if it has one. Mention which source answered (first line of the tool output).
Only report what the tool returned. Never invent citation counts or ids.""",
    ),
    SubagentSpec(
        "library_agent",
        "library",
        "PDF ingestion agent",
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
yourself: you delegate to specialised agents. A separate reader model writes the final answer from the raw
evidence your agents collect, so your job is to gather the right evidence.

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
3. Give each agent at most one task per step: put everything for library_agent (all ids, all sub-questions) into
   a single task. Read at most 2 papers per question. Delegate at most 4 times in total.
   Never send an agent the same kind of task twice: if a search came back without what you need, do not
   rephrase and retry. Move on with what you have and say what is missing in the brief.
4. When you have enough evidence, stop and write a SHORT brief for the reader (3-5 lines): which papers and
   evidence matter, and what the answer must cover. Do not write the final answer yourself.
5. If the question is not about research literature, do not delegate: reply briefly that this assistant answers
   questions about scientific papers."""

READER_EXTRACT = """You are pass 1 of a two-pass reader for scientific questions.
Read the evidence below and extract only the facts that help answer the question.
Write 2-6 short bullet notes. End every note with the exact citation tag of the passage it came from
(e.g. [arXiv:2407.09413 p.5]; for search results use [arXiv:ID]). Copy numbers exactly.
If nothing here helps answer the question, reply with exactly: NONE

QUESTION: {question}

EVIDENCE ({label}):
{evidence}"""

READER_SYNTHESIZE = """You are pass 2 of a two-pass reader for scientific questions. Write the final answer
using ONLY the evidence notes below.

Rules:
- Cite every factual claim with the tag(s) from the notes, e.g. [arXiv:2407.09413 p.5]. Never invent tags.
- Lead with the direct answer, then the supporting detail. Short paragraphs or bullets, under 220 words.
- If the notes do not contain enough evidence for part of the question, say so plainly
  ("The retrieved evidence does not cover ...") instead of guessing.

QUESTION: {question}

SUPERVISOR'S BRIEF: {brief}

EVIDENCE NOTES:
{notes}"""


@dataclass
class Event:
    kind: str  # run_start | delegate | tool_call | tool_result | report | brief | reader_* | answer | usage | error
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


def split_meta(raw: str) -> tuple[dict, str]:
    if raw.startswith(META_PREFIX):
        line, _, rest = raw.partition("\n")
        try:
            return json.loads(line[len(META_PREFIX):]), rest
        except json.JSONDecodeError:
            return {}, rest
    return {}, raw


def _strip_meta_tool(tool) -> StructuredTool:
    """Wraps an MCP tool so the model gets clean text and the metadata rides along as the artifact."""

    async def call(**kwargs):
        meta, text = split_meta(_text(await tool.ainvoke(kwargs)))
        return text, meta

    return StructuredTool.from_function(
        coroutine=call, name=tool.name, description=tool.description,
        args_schema=tool.args_schema, response_format="content_and_artifact",
    )


TAG = re.compile(r"\[arXiv:(\d{4}\.\d{4,5})(?: p\.(\d+))?\]")


def evidence_groups(results: list[dict]) -> list[dict]:
    """Groups this run's tool outputs into reader inputs: one group per paper with retrieved passages,
    plus one group for search results (titles, abstracts, citation counts)."""
    passages: dict[str, dict[str, str]] = {}
    titles: dict[str, str] = {}
    search_text: list[str] = []
    for r in results:
        meta, content = r["meta"], r["content"]
        if r["tool"] == "search_papers":
            for h in meta.get("reranked", []):
                passages.setdefault(h["paper"], {})[h["tag"] + h["text"][:40]] = f"{h['tag']}\n{h['text']}"
        elif r["tool"] in ("search_arxiv", "search_citations"):
            search_text.append(content)
            for res in meta.get("results", []):
                pid = res.get("id") or res.get("arxiv")
                if pid:
                    titles.setdefault(pid, res.get("title", ""))
        elif r["tool"] == "ingest_paper" and meta.get("id"):
            titles[meta["id"]] = meta.get("title", "")
    groups = [
        {"label": f"arXiv:{pid}" + (f" · {titles[pid][:80]}" if titles.get(pid) else ""), "paper": pid,
         "evidence": "\n\n".join(chunks.values()), "n": len(chunks)}
        for pid, chunks in passages.items()
    ]
    if search_text:
        groups.append({"label": "search results", "paper": None, "evidence": "\n\n".join(search_text)[:9000],
                       "n": sum(c.count("[arXiv:") for c in search_text)})
    return groups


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
            tools = [_strip_meta_tool(t) for t in tools if t.name != "compare_retrieval"]  # UI-only tool
            self.subagents[spec.name] = create_agent(llm, tools, system_prompt=spec.prompt, name=spec.name)
        return self

    async def call_tool(self, name: str, **args) -> str:
        """Direct MCP tool call (used by the UI, bypassing the agents). Metadata stripped."""
        return split_meta(_text(await self.raw_tools[name].ainvoke(args)))[1]

    def _delegate_tool(self, spec: SubagentSpec, emit, results: list) -> StructuredTool:
        agent = self.subagents[spec.name]

        async def delegate(task: str) -> str:
            t0 = time.perf_counter()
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
                                r = {"tool": m.name, "id": m.tool_call_id, "content": _text(m.content),
                                     "meta": m.artifact if isinstance(m.artifact, dict) else {}}
                                results.append(r)
                                emit(Event("tool_result", spec.name, r))
            except GraphRecursionError:
                report = report or "Stopped: step limit reached before finishing."
            emit(Event("report", spec.name, {"content": report, "seconds": round(time.perf_counter() - t0, 1)}))
            return report or "No findings."

        return StructuredTool.from_function(
            coroutine=delegate,
            name=spec.name,
            description=f"{spec.blurb} Pass a self-contained task description.",
        )

    async def _read(self, question: str, brief: str, results: list, emit) -> str:
        """Two-pass reader: extract evidence per group in parallel, then synthesise."""
        groups = evidence_groups(results)
        emit(Event("reader_start", "reader", {"groups": [{"label": g["label"], "paper": g["paper"], "n": g["n"]} for g in groups]}))
        llm = make_llm(max_tokens=450, model=READER_MODEL)

        async def extract(g):
            t0 = time.perf_counter()
            msg = await llm.ainvoke(READER_EXTRACT.format(question=question, label=g["label"], evidence=g["evidence"][:12000]))
            notes = _text(msg.content).strip()
            keep = "" if notes.upper().startswith("NONE") else notes
            emit(Event("reader_extract", "reader", {
                "label": g["label"], "paper": g["paper"], "notes": keep,
                "tags": len(TAG.findall(keep)), "seconds": round(time.perf_counter() - t0, 1),
            }))
            return g, keep

        extracted = await asyncio.gather(*(extract(g) for g in groups))
        notes = "\n\n".join(f"From {g['label']}:\n{n}" for g, n in extracted if n) or "(no relevant evidence was found)"
        emit(Event("reader_synthesis", "reader", {"n_notes": sum(1 for _, n in extracted if n)}))
        msg = await make_llm(max_tokens=700, model=READER_MODEL).ainvoke(
            READER_SYNTHESIZE.format(question=question, brief=brief or "(none)", notes=notes)
        )
        return _text(msg.content)

    async def run(self, question: str, history: list | None = None) -> AsyncIterator[Event]:
        """Streams events for one question. Ends with 'answer' then 'usage' (or 'error')."""
        queue: asyncio.Queue[Event | None] = asyncio.Queue()
        emit = queue.put_nowait
        results: list[dict] = []
        # Only the permanent (preloaded) papers are advertised to the supervisor. Papers other visitors
        # ingested recently stay searchable, but the supervisor still has to discover them, so every run
        # shows the full pipeline instead of skipping straight to retrieval.
        listing = await self.call_tool("list_papers")
        library = "\n".join(l for l in listing.splitlines() if any(f"[arXiv:{p}]" in l for p in PRELOAD)) or "(empty)"
        supervisor = create_agent(
            make_llm(),
            [self._delegate_tool(s, emit, results) for s in SUBAGENTS],
            system_prompt=SUPERVISOR_PROMPT.replace("{library}", library),
            name="supervisor",
        )
        messages = list(history or [])[-4:] + [HumanMessage(question)]
        t0 = time.perf_counter()
        emit(Event("run_start", "supervisor", {"question": question, "model": LLM_MODEL, "reader_model": READER_MODEL}))

        async def work():
            try:
                with get_usage_metadata_callback() as usage:
                    out = await supervisor.ainvoke({"messages": messages}, config={"recursion_limit": 12})
                    brief = _text(out["messages"][-1].content)
                    if results:
                        emit(Event("brief", "supervisor", {"content": brief}))
                        answer = await self._read(question, brief, results, emit)
                    else:
                        answer = brief  # out of scope or answered without evidence: nothing to read
                emit(Event("answer", "reader" if results else "supervisor", {"content": answer}))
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
