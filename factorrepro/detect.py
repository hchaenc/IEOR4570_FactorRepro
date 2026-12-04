"""Which factor(s) does this paper construct? A quick, free guess made right after upload.

No model call: count family-specific phrases on every page (whole words, after the same normalisation
the retriever uses). The UI turns the result into goal suggestions, so the user does not have to know
the paper's factor in advance. The extractor still reads the paper properly afterwards; this only picks
what to ask it for.

    detect_factors(doc) -> [{"family": "momentum", "label": "Momentum", "goal": "...", "score": 215,
                             "pages": [25, 8, 3], "supported": True}, ...]   # best first
"""

from __future__ import annotations

import re
from collections import Counter

from factorrepro.retrieval import PaperDocument, normalize

# family -> (label, goal text, phrases). Phrases are lower-case and matched as whole words.
FAMILIES: dict[str, tuple[str, str, list[str]]] = {
    "value": ("Value (HML)", "Rebuild the HML value factor",
              ["book-to-market", "book/market", "be/me", "hml", "high minus low", "value premium", "value stocks"]),
    "momentum": ("Momentum", "Rebuild the momentum strategy",
                 ["momentum", "relative strength", "winners", "losers", "past winners", "prior returns",
                  "past returns", "wml", "umd"]),
    "size": ("Size (SMB)", "Rebuild the SMB size factor",
             ["smb", "small minus big", "size effect", "market equity", "firm size"]),
    "profitability": ("Profitability (RMW)", "Rebuild the profitability factor RMW",
                      ["operating profitability", "profitability", "rmw", "robust minus weak"]),
    "investment": ("Investment (CMA)", "Rebuild the investment factor CMA",
                   ["asset growth", "investment", "cma", "conservative minus aggressive"]),
    "short_term_reversal": ("Short-term reversal", "Rebuild the short-term reversal factor",
                            ["short-term reversal", "short term reversal", "previous month", "prior month return"]),
    "long_term_reversal": ("Long-term reversal", "Rebuild the long-term reversal factor",
                           ["long-term reversal", "long term reversal", "overreaction", "contrarian"]),
}
# families the compiler can match to data (factorrepro/bridge.py FAMILY_TO_METHOD)
SUPPORTED = {"value", "momentum", "profitability", "investment", "short_term_reversal", "long_term_reversal"}

MIN_SCORE = 3          # fewer mentions than this is noise (a citation, a passing remark)
MIN_SHARE_OF_TOP = 0.25  # keep a runner-up only if it is a real topic of the paper too

_PATTERNS = {f: [re.compile(r"(?<![a-z0-9])" + re.escape(p) + r"(?![a-z0-9])") for p in phrases]
             for f, (_, _, phrases) in FAMILIES.items()}


def detect_factors(doc: PaperDocument, max_pages: int = 3) -> list[dict]:
    texts = [normalize(p) for p in doc.pages]
    found = []
    for fam, pats in _PATTERNS.items():
        per_page = Counter()
        for i, t in enumerate(texts):
            n = sum(len(p.findall(t)) for p in pats)
            if n:
                per_page[i + 1] = n
        score = sum(per_page.values())
        if score >= MIN_SCORE:
            label, goal, _ = FAMILIES[fam]
            found.append({"family": fam, "label": label, "goal": goal, "score": score,
                          "pages": [p for p, _ in per_page.most_common(max_pages)], "supported": fam in SUPPORTED})
    found.sort(key=lambda d: -d["score"])
    if found:
        top = found[0]["score"]
        found = [d for d in found if d["score"] >= MIN_SHARE_OF_TOP * top]
    return found
