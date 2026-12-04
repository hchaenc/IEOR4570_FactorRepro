"""Tool definitions exposed to the model.

Owner: B. The extractor and critic may call two read-only tools on the uploaded paper:

  search_pages(query)  -> best-matching pages with snippets (BM25 over page text)
  read_page(page)      -> full text of one page

The model asks for a tool by replying {"action": "search", "query": ...} or {"action": "read_page", "page": n};
`ToolBox.dispatch` runs it, enforces the call budget, and logs every call in the shape app.ToolCall uses
({agent, name, args, result}), so the UI shows exactly which searches and pages the answer came from.
The model never gets a tool that computes returns or reads reference factor series.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from factorrepro.retrieval import PaperDocument, PaperReadError

MAX_PAGE_CHARS = 7000   # long pages are cut so one read cannot blow the prompt
RESULT_PREVIEW = 300    # characters of each tool result kept in the UI log

TOOL_SPECS = """Tools you can call (reply with exactly one JSON object):
  {"action": "search", "query": "<words>"}      -> top pages for the query, with snippets
  {"action": "read_page", "page": <int>}         -> full text of that page
When you have enough evidence, reply with {"action": "submit", ...} as described below."""


@dataclass
class ToolBox:
    doc: PaperDocument
    agent: str                       # "Extractor" or "Critic", shown in the UI
    max_calls: int = 4
    log: list[dict] = field(default_factory=list)
    pages_read: set[int] = field(default_factory=set)
    queries: list[str] = field(default_factory=list)
    on_call: Callable[[dict], None] | None = None

    @property
    def remaining(self) -> int:
        return self.max_calls - sum(1 for e in self.log if e["agent"] == self.agent and e["name"] != "seed_search")

    def record(self, name: str, args: dict, result: str) -> None:
        entry = {"agent": self.agent, "name": name, "args": args,
                 "result": result if len(result) <= RESULT_PREVIEW else result[:RESULT_PREVIEW] + "..."}
        self.log.append(entry)
        if self.on_call is not None:
            self.on_call(entry)

    def search(self, query: str, k: int = 4, seed: bool = False) -> str:
        query = str(query)[:200]
        hits = self.doc.search(query, k=k)
        self.queries.append(query)
        lines = [f"[page {h.page}{' (appendix)' if h.is_appendix else ''}] {h.snippet}" for h in hits]
        out = "\n".join(lines) if lines else "no matching pages"
        self.record("seed_search" if seed else "search_pages", {"query": query}, out)
        return out

    def read_page(self, page: int) -> str:
        try:
            text = self.doc.read_page(int(page))
        except (PaperReadError, TypeError, ValueError) as e:
            out = f"error: {e}"
            self.record("read_page", {"page": page}, out)
            return out
        self.pages_read.add(int(page))
        if len(text) > MAX_PAGE_CHARS:
            text = text[:MAX_PAGE_CHARS] + "\n[... page truncated ...]"
        self.record("read_page", {"page": int(page)}, text)
        return text

    def dispatch(self, action: dict) -> str:
        """Run one model-requested tool call. Over budget -> an instruction to submit instead."""
        if self.remaining <= 0:
            return "tool budget used up: submit your answer now from the pages you have"
        name = action.get("action")
        if name == "search":
            return self.search(action.get("query", ""))
        if name == "read_page":
            return self.read_page(action.get("page", 0))
        return f"unknown action {name!r}; use search, read_page or submit"


def page_block(doc: PaperDocument, pages: list[int]) -> str:
    """Pages formatted for a prompt, each clearly labelled with its PDF page number."""
    parts = []
    for p in pages:
        text = doc.read_page(p)
        if len(text) > MAX_PAGE_CHARS:
            text = text[:MAX_PAGE_CHARS] + "\n[... page truncated ...]"
        tag = " (appendix)" if doc.is_appendix(p) else ""
        parts.append(f"=== PAGE {p}{tag} ===\n{text}")
    return "\n\n".join(parts)
