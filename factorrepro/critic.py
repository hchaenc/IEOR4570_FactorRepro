"""Second pass against the paper text: direction, window, grouping, weighting. At most one revision; never looks at reference numbers.

Owner: B. Critic step of Generator/Critic.

  1. rule_checks: deterministic consistency checks (e.g. "winners minus losers" but direction low_minus_high,
     formation window start <= end, sample end before start, claims whose quote is not on the cited page)
  2. the Critic model independently re-reads the pages (cited pages + its own retrieval for the factor family)
     and lists concrete issues, each with a page quote. It sees the paper and the form only: no returns,
     no reference factor series, no data library.
  3. if there are issues, the Generator revises ONCE (extractor.revise). Only fields named in an issue may
     change; anything else the revision touches is reverted, so the critic step cannot silently rewrite
     correct fields.
  4. enforce_evidence: claims still lacking a verified quote become unknown.

The report keeps the spec before and after, so evals can measure whether the critic fixed or broke fields.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

from factorrepro import extractor
from factorrepro.llm import LLM
from factorrepro.research_spec import SPEC_FIELDS, ResearchSpec, diff_specs
from factorrepro.retrieval import FAMILY_QUERIES, PaperDocument, gather_context, goal_families, verify_quote
from factorrepro.tools import page_block

FOCUS = ("direction", "long_leg", "short_leg", "formation_start_lag", "formation_end_lag",
         "holding_period_months", "sort_variables", "sort_shape", "weighting", "frequency")

SYSTEM = f"""You are a careful referee checking a form that describes how a paper builds a factor portfolio.
You get the user's goal, pages of the paper and the form. Check each field against the page text, focusing on:
direction (which side is long), formation window lags, holding period, grouping/breakpoints, weighting,
frequency, and whether the form describes the factor the user asked about.

Rules:
- Judge only from the page text. Do not use what you remember about the paper or about standard definitions.
- Raise an issue only when the page text shows the form is wrong, a claim is unsupported, or a stated detail
  was missed. Every issue must quote the page that shows the problem (verbatim, with page number).
- "unknown" is correct when the pages do not say it. Do not ask for a value the paper does not give.
- List ONLY fields that need a change. Do not list a field to confirm it is right: an issue whose
  suggested_value equals the form's value is not an issue. If nothing needs changing, verdict is "ok".
- You cannot see any return data and must not reason about what numbers the factor should produce.

Reply with JSON:
{{"verdict": "ok" | "revise",
  "issues": [{{"field": "<one of {list(SPEC_FIELDS)}>", "problem": "<what is wrong>",
              "suggested_value": <value or null>, "suggested_status": "stated" | "inferred" | "unknown",
              "evidence": [{{"page": <int>, "quote": "<verbatim>"}}]}}]}}"""

_LONG_WORDS = ("winner", "high", "value", "robust", "conservative", "small")
_SHORT_WORDS = ("loser", "low", "growth", "weak", "aggressive", "big")


@dataclass
class CriticReport:
    verdict: str                       # ok | revise | skipped
    rule_issues: list[dict]
    model_issues: list[dict]
    accepted_issues: list[dict]        # issues whose quotes were found on the cited page
    rejected_issues: list[dict]        # issues dropped: bad field name or quote not on the page
    revised: bool
    changes: list[dict]                # field-level diff before -> after
    reverted_fields: list[str]         # fields the revision changed without an issue (put back)
    downgraded_fields: list[str]       # claims turned unknown for lack of verified evidence
    spec_before: ResearchSpec
    spec_after: ResearchSpec
    pages_checked: list[int]
    seconds: float = 0.0
    notes: list[str] = field(default_factory=list)
    # One entry per issue sent to the revision: was the flagged field changed or kept, and why it was raised.
    issue_outcomes: list[dict] = field(default_factory=list)
    # "issues" that only restate the form's current value: not sent to the revision (saves a model call)
    confirmed_issues: list[dict] = field(default_factory=list)
    kept_fields: list[str] = field(default_factory=list)  # flagged, but the revision kept the value

    def to_dict(self) -> dict:
        return {"verdict": self.verdict, "rule_issues": self.rule_issues, "model_issues": self.model_issues,
                "accepted_issues": self.accepted_issues, "rejected_issues": self.rejected_issues,
                "revised": self.revised, "changes": self.changes, "reverted_fields": self.reverted_fields,
                "issue_outcomes": self.issue_outcomes, "kept_fields": self.kept_fields,
                "confirmed_issues": self.confirmed_issues,
                "downgraded_fields": self.downgraded_fields, "pages_checked": self.pages_checked,
                "spec_before": self.spec_before.model_dump(), "spec_after": self.spec_after.model_dump(),
                "seconds": self.seconds, "notes": self.notes}


def rule_checks(spec: ResearchSpec, evidence_problems: list[dict] | None = None) -> list[dict]:
    """Deterministic checks that need no model. Each issue names a field and the problem."""
    issues = [dict(p, source="evidence_check") for p in (evidence_problems or [])]
    v = spec.values()
    s, e = v.get("formation_start_lag"), v.get("formation_end_lag")
    if s is not None and e is not None and s < e:
        issues.append({"field": "formation_start_lag", "source": "rule",
                       "problem": f"window starts at t-{s} but ends at t-{e}; start lag must be >= end lag"})
    if v.get("sample_start") and v.get("sample_end") and v["sample_start"] > v["sample_end"]:
        issues.append({"field": "sample_end", "source": "rule", "problem": "sample ends before it starts"})
    fam = v.get("factor_family")
    named = goal_families(spec.user_goal or "")
    if fam and fam != "unknown" and len(named) == 1 and fam != named[0]:
        issues.append({"field": "factor_family", "source": "rule",
                       "problem": f"the user's goal asks for {named[0]} but the form says {fam}; describe the "
                                  f"factor the goal names (papers often build several factors side by side)"})
    # Short- vs long-term reversal is decided by the ranking window; a window that contradicts the family
    # usually means the windows of two factors listed together ("respectively") were swapped.
    if fam == "short_term_reversal" and s is not None and s > 3:
        issues.append({"field": "formation_start_lag", "source": "rule",
                       "problem": f"short-term reversal with a ranking window starting at t-{s}; check which "
                                  f"window the paper gives for THIS factor"})
    if fam == "long_term_reversal" and s is not None and s < 13:
        issues.append({"field": "formation_start_lag", "source": "rule",
                       "problem": f"long-term reversal with a ranking window starting at t-{s}; check which "
                                  f"window the paper gives for THIS factor (e.g. prior (13-60) -> start 60, end 13)"})
    if fam == "momentum":
        for f in ("formation_start_lag", "formation_end_lag"):
            if v.get(f) is None:
                issues.append({"field": f, "source": "rule",
                               "problem": "momentum construction without a ranking window; check the paper again"})
    long_leg, short_leg, direction = (str(v.get("long_leg") or "").lower(), str(v.get("short_leg") or "").lower(),
                                      v.get("direction"))
    if direction and long_leg and short_leg:
        # "losers" on the long side with high_minus_low (or winners on the short side) is a sign error.
        if direction == "high_minus_low" and ("loser" in long_leg or "winner" in short_leg):
            issues.append({"field": "direction", "source": "rule",
                           "problem": "legs say long losers / short winners but direction is high_minus_low"})
        if direction == "low_minus_high" and ("winner" in long_leg or "loser" in short_leg):
            issues.append({"field": "direction", "source": "rule",
                           "problem": "legs say long winners / short losers but direction is low_minus_high"})
    return issues


def _accept(issue: dict, doc: PaperDocument) -> tuple[bool, str]:
    if issue.get("field") not in SPEC_FIELDS:
        return False, f"unknown field {issue.get('field')!r}"
    evs = issue.get("evidence") or []
    if not evs:
        return False, "no evidence quote"
    for ev in evs:
        try:
            if verify_quote(doc, int(ev.get("page", 0)), str(ev.get("quote", ""))):
                return True, ""
        except (TypeError, ValueError):
            continue
    return False, "quote not found on the cited page"


def _merge_only_flagged(before: ResearchSpec, revised: ResearchSpec, flagged: set[str]) -> tuple[ResearchSpec, list[str]]:
    """Keep the revision only for flagged fields; put back anything else it changed."""
    merged = before.model_copy(deep=True)
    reverted = []
    for name in SPEC_FIELDS:
        b, r = getattr(before, name), getattr(revised, name)
        if name in flagged:
            setattr(merged, name, r.model_copy(deep=True))
        elif (b.value, b.status) != (r.value, r.status):
            reverted.append(name)
    merged.ambiguities = list(dict.fromkeys(before.ambiguities + revised.ambiguities))
    return merged, reverted


def review(doc: PaperDocument, goal: str, extraction: extractor.ExtractionResult, llm: LLM,
           max_pages: int = 6) -> CriticReport:
    t0 = time.monotonic()
    spec = extraction.spec
    before = spec.model_copy(deep=True)
    rules = rule_checks(spec, extraction.evidence_problems)

    # Independent retrieval: the critic does not reuse the generator's page choice wholesale.
    family = spec.factor_family.value
    queries = [goal] + FAMILY_QUERIES.get(family or "", []) + [
        "portfolios formed sorted breakpoints", "value-weighted equal-weighted", "holding period rebalanced"]
    own_pages, _ = gather_context(doc, queries, max_pages=max_pages)
    pages = sorted(set(own_pages) | set(spec.cited_pages()))[: max_pages + 4]

    user = (f"USER GOAL: {goal}\n\nPAGES:\n\n{page_block(doc, pages)}\n\n"
            f"FORM TO CHECK:\n{extractor.spec_for_prompt(spec)}\n\n"
            f"AUTOMATIC CHECKS ALREADY FOUND:\n{json.dumps(rules, ensure_ascii=False)}")
    reply = llm.json(SYSTEM, user, purpose="critic")
    raw_issues = reply.get("issues") or []
    if not isinstance(raw_issues, list):
        raw_issues = []
    accepted, rejected, confirmed = [], [], []
    for it in raw_issues:
        if not isinstance(it, dict):
            continue
        if is_confirmation(it, spec):
            confirmed.append(it)
            continue
        ok, why = _accept(it, doc)
        (accepted if ok else rejected).append(it if ok else dict(it, rejected_because=why))

    to_fix = accepted + [r for r in rules if r.get("field") in SPEC_FIELDS]
    revised = False
    reverted: list[str] = []
    after = spec
    notes = []
    if to_fix:
        new_spec, _ = extractor.revise(doc, goal, spec, to_fix, pages, llm)
        after, reverted = _merge_only_flagged(spec, new_spec, {i["field"] for i in to_fix})
        revised = True
        if reverted:
            notes.append(f"revision changed unflagged fields {reverted}; those changes were reverted")
    extractor.verify_evidence(after, doc)
    downgraded = extractor.enforce_evidence(after)
    outcomes, kept = issue_outcomes(to_fix, before, after)
    if confirmed:
        notes.append(f"{len(confirmed)} critic item(s) only confirmed the current value "
                     f"({', '.join(str(c.get('field')) for c in confirmed)}); not sent for revision")
    if kept:
        notes.append(f"revision kept {len(kept)} flagged field(s) unchanged ({', '.join(kept)}): the generator "
                     "re-read the quoted pages and did not find support for a change")
    return CriticReport(
        verdict="revise" if to_fix else "ok", rule_issues=rules, model_issues=raw_issues,
        accepted_issues=accepted, rejected_issues=rejected, revised=revised,
        changes=diff_specs(before, after), reverted_fields=reverted, downgraded_fields=downgraded,
        spec_before=before, spec_after=after, pages_checked=pages,
        seconds=round(time.monotonic() - t0, 3), notes=notes, issue_outcomes=outcomes, kept_fields=kept,
        confirmed_issues=confirmed)


def _norm_value(v):
    """Comparable form of a field value: case/space-insensitive, lists and "a, b" strings as sorted tuples."""
    if isinstance(v, (list, tuple)):
        return tuple(sorted(str(_norm_value(x)) for x in v))
    if isinstance(v, bool) or v is None:
        return v
    if isinstance(v, (int, float)):
        return float(v)
    t = " ".join(str(v).strip().lower().split())
    try:
        return float(t)
    except ValueError:
        pass
    if "," in t:
        return tuple(sorted(x.strip() for x in t.split(",") if x.strip()))
    return t


def is_confirmation(issue: dict, spec: ResearchSpec) -> bool:
    """True when the critic's "issue" suggests exactly what the form already says (value and status)."""
    name = issue.get("field")
    if name not in SPEC_FIELDS or "suggested_value" not in issue or issue.get("suggested_value") is None:
        return False
    current = getattr(spec, name)
    if current.value is None or _norm_value(issue["suggested_value"]) != _norm_value(current.value):
        return False
    status = issue.get("suggested_status")
    return status in (None, "", current.status)


def issue_outcomes(issues: list[dict], before: ResearchSpec, after: ResearchSpec) -> tuple[list[dict], list[str]]:
    """For each issue sent to the revision: the field before/after and whether it changed.

    "accepted issues=3; changes=0" used to look like the critic was ignored; this says which flagged
    fields the revision kept and why each was raised, so the trace explains it.
    """
    out, kept = [], []
    for it in issues:
        name = it.get("field")
        if name not in SPEC_FIELDS:
            continue
        b, a = getattr(before, name), getattr(after, name)
        changed = (b.value, b.status) != (a.value, a.status)
        out.append({"field": name, "source": it.get("source", "critic"), "problem": it.get("problem"),
                    "suggested_value": it.get("suggested_value"),
                    "before": {"value": b.value, "status": b.status},
                    "after": {"value": a.value, "status": a.status},
                    "outcome": "changed" if changed else "kept"})
        if not changed and name not in kept:
            kept.append(name)
    return out, kept
