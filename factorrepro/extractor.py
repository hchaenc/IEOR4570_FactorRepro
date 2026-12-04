"""Fill a ResearchSpec from paper text, with page-level evidence; unknowns stay unknown.

Owner: B. Generator step of Generator/Critic.

Flow:
  1. seed retrieval: the user's goal + family keywords -> up to 6 pages (retrieval.gather_context)
  2. the model reads those pages and may call search_pages / read_page a few more times (tools.ToolBox)
  3. it submits a spec as JSON; Pydantic validates it (bad types / vocabularies are rejected, one repair try)
  4. every evidence quote is checked against the cited page (retrieval.verify_quote)

The paper title is never used to look up an answer: the model only sees page text and is told not to use
what it remembers about the paper.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from pydantic import ValidationError

from factorrepro.llm import LLM, LLMError
from factorrepro.research_spec import FIELD_HELP, SPEC_FIELDS, ResearchSpec, SpecField
from factorrepro.retrieval import PaperDocument, gather_context, seed_queries, verify_quote
from factorrepro.tools import TOOL_SPECS, ToolBox, page_block


class ExtractionError(RuntimeError):
    """No valid ResearchSpec could be produced (technical failure, not 'the paper cannot be replicated')."""


SPEC_JSON_FORMAT = """{"action": "submit",
 "target_description": "<one sentence: which factor of the paper this is>",
 "fields": {
   "<field name>": {"value": <value or null>, "status": "stated" | "inferred" | "unknown",
                    "evidence": [{"page": <int>, "quote": "<verbatim text copied from that page, <= 300 chars>"}],
                    "raw": "<paper's own wording if it does not fit the vocabulary, else null>",
                    "note": "<optional short note>"},
   ...one entry for every field...
 },
 "ambiguities": ["<conflicting or unclear statements in the paper, with page numbers>"]}"""

RULES = """Rules:
- Use ONLY the page text you are shown or read with tools. Do not use what you remember about this paper
  or about standard factor definitions. If the pages do not say it, the field is "unknown" with value null.
- "stated": the paper says it explicitly. "inferred": it follows directly from what the paper says
  (e.g. "buy winners, sell losers" sorted on prior return -> direction high_minus_low). Both need evidence.
- Every evidence quote must be copied verbatim from the page whose number you give. Keep quotes short.
- Describe the factor the USER'S GOAL asks about. If the paper builds several factors, ignore the others.
  If the goal's factor is not in the paper, set factor_family "unknown" and explain in ambiguities.
- formation_start_lag / formation_end_lag: a ranking window "from t-12 to t-2" is 12 and 2; "past 6 months,
  no skip" is 6 and 1; "prior (13-60) returns" is 60 and 13; "prior (1-1)" is 1 and 1. Only for return-based
  sorts; otherwise unknown.
- Papers often describe several factors in one sentence ("ST-Rev, LT-Rev and Mom ... on prior (1-1), (13-60)
  and (2-12) returns, respectively"). Pair each factor with its own item in order, and keep only the one
  the goal asks about. factor_family must be the family the goal names when the paper builds it.
- If two passages disagree (e.g. main text vs appendix), report the one that defines the construction and
  list the conflict in ambiguities.
- Ambiguities describe what the paper says, neutrally and in at most two sentences. Do not call the paper's
  wording a typo or an error: terms like "top decile" can depend on the sort order the paper states
  (ranked in ascending order, the first or "top" portfolio holds the lowest returns). Quote the wording and
  say how you read it."""


def fields_help() -> str:
    return "\n".join(f"  {n}: {FIELD_HELP[n]}" for n in SPEC_FIELDS)


SYSTEM = f"""You read empirical asset-pricing papers and record exactly how a factor portfolio is built.
You fill a fixed form ("ResearchSpec"). Fields:
{fields_help()}

{RULES}

{TOOL_SPECS}

Final answer format:
{SPEC_JSON_FORMAT}"""


@dataclass
class ExtractionResult:
    spec: ResearchSpec
    pages_shown: list[int]
    pages_read: list[int]
    search_log: list[dict]
    tool_calls: list[dict]
    evidence_problems: list[dict]
    repaired: bool = False
    seconds: float = 0.0
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"spec": self.spec.model_dump(), "pages_shown": self.pages_shown, "pages_read": self.pages_read,
                "search_log": self.search_log, "tool_calls": self.tool_calls,
                "evidence_problems": self.evidence_problems, "repaired": self.repaired,
                "seconds": self.seconds, "notes": self.notes}


# ------------------------------------------------------------------ spec building and evidence

def _clip(text: str, limit: int) -> str:
    """Shorten at a sentence end where possible, and say so, instead of cutting mid-word."""
    text = text.strip()
    if len(text) <= limit:
        return text
    cut = text[:limit]
    end = max(cut.rfind(". "), cut.rfind("; "))
    return (cut[:end + 1] if end > limit // 2 else cut.rstrip()) + " …"


def build_spec(payload: dict, paper_id: str, goal: str) -> ResearchSpec:
    """Model JSON -> validated ResearchSpec. Unknown field names are an error; missing fields are unknown."""
    fields = payload.get("fields")
    if not isinstance(fields, dict):
        raise ValueError("'fields' must be an object with one entry per field")
    extra = sorted(set(fields) - set(SPEC_FIELDS))
    if extra:
        raise ValueError(f"unknown field names {extra}; allowed: {list(SPEC_FIELDS)}")
    data: dict = {"paper_id": paper_id, "user_goal": goal,
                  "target_description": str(payload.get("target_description") or "")[:300],
                  "ambiguities": [_clip(str(a), 600) for a in (payload.get("ambiguities") or [])][:10]}
    for name in SPEC_FIELDS:
        f = fields.get(name)
        if f is None:
            continue
        if not isinstance(f, dict):
            raise ValueError(f"field {name!r} must be an object with value/status/evidence")
        data[name] = f
    return ResearchSpec.model_validate(data)


def verify_evidence(spec: ResearchSpec, doc: PaperDocument) -> list[dict]:
    """Mark each evidence quote verified/not; list fields whose claim has no verified quote."""
    problems = []
    for name, f in spec.fields().items():
        for ev in f.evidence:
            ev.verified = verify_quote(doc, ev.page, ev.quote)
        if f.status != "unknown":
            if not f.evidence:
                problems.append({"field": name, "problem": "no evidence given"})
            elif not any(ev.verified for ev in f.evidence):
                problems.append({"field": name, "problem": "quote not found on the cited page",
                                 "cited_pages": [ev.page for ev in f.evidence]})
    return problems


def enforce_evidence(spec: ResearchSpec) -> list[str]:
    """Final guardrail: a claim with no verified quote becomes unknown. Returns the fields downgraded."""
    downgraded = []
    for name, f in spec.fields().items():
        if f.status != "unknown" and not any(ev.verified for ev in f.evidence):
            setattr(spec, name, SpecField(status="unknown", evidence=f.evidence, raw=f.raw,
                                          note=f"downgraded: claimed {f.value!r} but no quote was found on the cited page"))
            downgraded.append(name)
    return downgraded


def spec_for_prompt(spec: ResearchSpec) -> str:
    out = {"target_description": spec.target_description, "ambiguities": spec.ambiguities, "fields": {}}
    for name, f in spec.fields().items():
        out["fields"][name] = {"value": f.value, "status": f.status, "raw": f.raw, "note": f.note,
                               "evidence": [{"page": e.page, "quote": e.quote} for e in f.evidence]}
    return json.dumps(out, ensure_ascii=False, indent=1)


# ------------------------------------------------------------------ the agent loop

def _submit_with_repair(llm: LLM, system: str, transcript: str, reply: dict, doc: PaperDocument,
                        goal: str, purpose: str) -> tuple[ResearchSpec, bool]:
    try:
        return build_spec(reply, doc.paper_id, goal), False
    except (ValidationError, ValueError) as e:
        err = str(e)[:1500]
    fix = llm.json(system, transcript + f"\n\nYOUR SUBMISSION WAS REJECTED by the validator:\n{err}\n"
                   "Resubmit the full corrected JSON (action submit). Use null/unknown rather than guessing.",
                   purpose=f"{purpose}_repair")
    try:
        return build_spec(fix, doc.paper_id, goal), True
    except (ValidationError, ValueError) as e:
        raise ExtractionError(f"model output failed validation twice: {str(e)[:500]}") from e


def extract(doc: PaperDocument, goal: str, llm: LLM, max_tool_calls: int = 4, seed_pages: int = 6,
            deadline: float | None = None, on_tool: Callable[[dict], None] | None = None) -> ExtractionResult:
    """Run the Generator. `deadline` is a time.monotonic() value; past it the model must submit."""
    t0 = time.monotonic()
    goal = goal.strip()
    if not goal:
        raise ExtractionError("the user goal is empty: say which factor to study")
    tools = ToolBox(doc, agent="Extractor", max_calls=max_tool_calls, on_call=on_tool)
    pages, search_log = gather_context(doc, seed_queries(goal, has_appendix=bool(doc.appendix_start)),
                                       max_pages=seed_pages)
    tools.record("seed_search", {"queries": [s["query"] for s in search_log], "pages": pages},
                 json.dumps({"pages": pages}))
    transcript = (f"USER GOAL: {goal}\nPAPER: {doc.n_pages} pages"
                  f"{f', appendix starts on page {doc.appendix_start}' if doc.appendix_start else ''}.\n"
                  f"Pages retrieved for the goal:\n\n{page_block(doc, pages)}\n\n"
                  "Read the pages. Call a tool if the construction details are elsewhere (e.g. an appendix), "
                  "otherwise submit.")
    reply = None
    for _ in range(max_tool_calls + 1):
        if deadline is not None and time.monotonic() > deadline:
            transcript += "\n\nTIME IS UP: submit now."
        reply = llm.json(SYSTEM, transcript, purpose="extract")
        action = reply.get("action", "submit" if "fields" in reply else None)
        if action == "submit":
            break
        result = tools.dispatch(reply)
        transcript += f"\n\nYOU CALLED: {json.dumps(reply)}\nRESULT:\n{result}"
        reply = None
    if reply is None:
        reply = llm.json(SYSTEM, transcript + "\n\nTool budget used up. Submit now.", purpose="extract_final")
    spec, repaired = _submit_with_repair(llm, SYSTEM, transcript, reply, doc, goal, "extract")
    problems = verify_evidence(spec, doc)
    return ExtractionResult(spec=spec, pages_shown=pages, pages_read=sorted(tools.pages_read),
                            search_log=search_log, tool_calls=tools.log, evidence_problems=problems,
                            repaired=repaired, seconds=round(time.monotonic() - t0, 3))


REVISE_INSTRUCTIONS = """A reviewer checked your form against the paper and raised the issues below.
For each issue: fix the field if the quoted page text supports the reviewer, otherwise keep your value.
Do not change fields the reviewer did not mention. This is your only revision.
Reply with the complete corrected form (action submit)."""


def revise(doc: PaperDocument, goal: str, spec: ResearchSpec, issues: list[dict], pages: list[int],
           llm: LLM) -> tuple[ResearchSpec, list[dict]]:
    """The single revision allowed after the Critic. Returns (revised spec, evidence problems)."""
    transcript = (f"USER GOAL: {goal}\n\nRELEVANT PAGES:\n\n{page_block(doc, pages)}\n\n"
                  f"YOUR FORM:\n{spec_for_prompt(spec)}\n\n{REVISE_INSTRUCTIONS}\n\n"
                  f"ISSUES:\n{json.dumps(issues, ensure_ascii=False, indent=1)}")
    reply = llm.json(SYSTEM, transcript, purpose="revise")
    revised, _ = _submit_with_repair(llm, SYSTEM, transcript, reply, doc, goal, "revise")
    return revised, verify_evidence(revised, doc)


__all__ = ["ExtractionError", "ExtractionResult", "LLMError", "build_spec", "enforce_evidence", "extract",
           "revise", "spec_for_prompt", "verify_evidence"]
