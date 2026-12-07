"""Answer evaluation: a deterministic citation check plus an LLM judge.

citation_check: every [arXiv:ID p.N] tag in the answer must match a passage the
library actually returned in this run; every bare [arXiv:ID] must appear in some
tool output. No model involved, so it cannot be argued with.

llm_judge: a separate model scores the answer against the evidence the agents
retrieved (not against its own knowledge). By default the judge is a stronger
model than the agent, to reduce self-preference bias.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

JUDGE_MODEL = os.getenv("JUDGE_MODEL", "gpt-4.1-mini")
BRACKET = re.compile(r"\[([^\[\]]*arXiv:[^\[\]]*)\]")
ID = re.compile(r"arXiv:\s*(\d{4}\.\d{4,5})")
PAGES = re.compile(r"p\.\s*(\d+)")


@dataclass
class CitationReport:
    cited: list[str] = field(default_factory=list)
    verified: list[str] = field(default_factory=list)
    unverified: list[str] = field(default_factory=list)

    @property
    def score(self) -> float | None:
        return len(self.verified) / len(self.cited) if self.cited else None


def extract_citations(answer: str) -> list[str]:
    """Normalises '[arXiv:X p.1, p.12]' and '[arXiv:X p.3; arXiv:Y]' into 'arXiv:X p.1', 'arXiv:X p.12', ..."""
    out: list[str] = []
    for inner in BRACKET.findall(answer):
        # split the bracket into segments, one per arXiv id
        parts = re.split(r"(?=arXiv:)", inner)
        for part in parts:
            m = ID.search(part)
            if not m:
                continue
            pages = PAGES.findall(part)
            out += [f"arXiv:{m.group(1)} p.{p}" for p in pages] or [f"arXiv:{m.group(1)}"]
    return list(dict.fromkeys(out))


def citation_check(answer: str, tool_outputs: list[str]) -> CitationReport:
    blob = "\n".join(tool_outputs)
    passages = set(re.findall(r"\[(arXiv:\d{4}\.\d{4,5} p\.\d+)\]", blob))
    rep = CitationReport(cited=extract_citations(answer))
    for c in rep.cited:
        ok = c in passages if " p." in c else c in blob
        (rep.verified if ok else rep.unverified).append(c)
    return rep


class Verdict(BaseModel):
    # Findings come first so the model commits to them before it scores.
    unsupported_claims: list[str] = Field(description="Claims not supported by the evidence (max 3, short). Empty if none.")
    citation_problems: list[str] = Field(description="Missing, wrong or decorative citations (max 3, short). Empty if none.")
    rationale: str = Field(description="One or two sentences")
    answer_quality: int = Field(ge=1, le=5, description="Does it directly and usefully answer the question? 5 = fully")
    faithfulness: int = Field(ge=1, le=5, description="Are its claims supported by the evidence? 5 = every claim")
    citation_accuracy: int = Field(ge=1, le=5, description="Do cited tags point to evidence supporting the attached claim?")


JUDGE_PROMPT = """You are a strict evaluator of a research assistant's answer.
Judge ONLY against the EVIDENCE below (the raw tool outputs the assistant saw), not your own knowledge.
Passages are tagged [arXiv:ID p.N]; search results are tagged [arXiv:ID].

Scoring (1-5 each):
- answer_quality: relevance and completeness for the question. If the evidence cannot answer it and the
  assistant says so honestly, that can still score well.
- faithfulness: 5 = every factual claim is supported by the evidence; 1 = mostly unsupported or contradicted.
- citation_accuracy: 5 = every claim carries a tag whose evidence supports it; lower for missing, wrong or
  decorative citations.
Consistency rules: list findings first. Any unsupported claim caps faithfulness at 3 (two or more: at most 2).
Any citation problem caps citation_accuracy at 3 (two or more: at most 2).

QUESTION:
{question}

EVIDENCE (truncated):
{evidence}

ANSWER:
{answer}"""


def llm_judge(question: str, answer: str, tool_outputs: list[str], max_evidence_chars: int = 24000) -> Verdict:
    evidence = "\n\n---\n\n".join(tool_outputs)[:max_evidence_chars] or "(no tool outputs)"
    llm = ChatOpenAI(
        model=JUDGE_MODEL,
        temperature=0,
        max_tokens=500,
        api_key=os.getenv("JUDGE_API_KEY") or os.getenv("OPENAI_API_KEY"),
        timeout=60,
    )
    return llm.with_structured_output(Verdict).invoke(
        JUDGE_PROMPT.format(question=question, evidence=evidence, answer=answer)
    )
