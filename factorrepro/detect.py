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
              ["book-to-market", "book to market", "book/market", "be/me", "hml", "value premium", "value stocks"]),
    "momentum": ("Momentum", "Rebuild the momentum strategy",
                 ["momentum", "relative strength", "winners minus losers", "wml", "umd"]),
    "size": ("Size (SMB)", "Rebuild the SMB size factor",
             ["smb", "small minus big", "size effect", "size premium", "small-firm effect", "small firm effect"]),
    "profitability": ("Profitability (RMW)", "Rebuild the profitability factor RMW",
                      ["operating profitability", "profitability", "rmw", "robust minus weak"]),
    "investment": ("Investment (CMA)", "Rebuild the investment factor CMA",
                   ["asset growth", "investment factor", "cma", "conservative minus aggressive"]),
    "short_term_reversal": ("Short-term reversal (ST_Rev)", "Rebuild the short-term reversal factor",
                            ["short-term reversal", "short term reversal", "st-rev", "st_rev", "strev",
                             "short-term and long-term reversal", "short-term, and long-term reversal",
                             "short- and long-term reversal"]),
    "long_term_reversal": ("Long-term reversal (LT_Rev)", "Rebuild the long-term reversal factor",
                           ["long-term reversal", "long term reversal", "lt-rev", "lt_rev", "ltrev",
                            # "long-term, and short-term reversal factor": the noun is shared
                            "long-term and short-term reversal", "long-term, and short-term reversal",
                            "long-term, short-term reversal", "long- and short-term reversal"]),
    "accruals": ("Accruals", "Rebuild the accruals anomaly (low minus high accruals)",
                 ["accruals", "accrual anomaly", "accrual component", "operating accruals"]),
    "net_issuance": ("Net share issues", "Rebuild the net share issuance anomaly",
                     ["net share issues", "net stock issues", "share issuance", "net issuance", "equity issuance",
                      "share repurchases"]),
    "low_beta": ("Low beta", "Rebuild the low-beta anomaly (low minus high beta)",
                 ["betting against beta", "low-beta", "low beta", "high-beta", "bab factor", "beta anomaly"]),
    "low_volatility": ("Low volatility", "Rebuild the low-volatility anomaly",
                       ["low volatility", "low-volatility", "total volatility", "volatility anomaly", "return variance"]),
    "idiosyncratic_volatility": ("Idiosyncratic volatility", "Rebuild the idiosyncratic volatility anomaly",
                                 ["idiosyncratic volatility", "idiosyncratic risk", "residual variance",
                                  "residual volatility"]),
    "earnings_yield": ("Earnings yield (E/P)", "Rebuild the earnings-to-price (E/P) effect",
                       ["earnings yield", "earnings-to-price", "earnings/price", "e/p", "price-earnings",
                        "price/earnings", "p/e ratio", "p/e ratios"]),
}
# families the compiler can match to data (factorrepro/bridge.py FAMILY_TO_METHOD)
SUPPORTED = {"value", "momentum", "profitability", "investment", "short_term_reversal", "long_term_reversal",
             "size", "accruals", "net_issuance", "low_beta", "low_volatility", "idiosyncratic_volatility",
             "earnings_yield"}

MIN_SCORE = 3          # fewer mentions than this is noise (a citation, a passing remark)
MIN_SHARE_OF_TOP = 0.25  # keep a runner-up only if it is a real topic of the paper too

_PATTERNS = {f: [re.compile(r"(?<![a-z0-9])" + re.escape(p) + r"(?![a-z0-9])") for p in phrases]
             for f, (_, _, phrases) in FAMILIES.items()}


def detect_factors(doc: PaperDocument, max_pages: int = 3, example_target: str | None = None) -> list[dict]:
    """Suggest supported targets. A bundled example has a designated target."""
    texts = [normalize(p) for p in doc.pages]
    found = []
    families = (example_target,) if example_target else (fam for fam in FAMILIES if fam in SUPPORTED)
    for fam in families:
        per_page = Counter()
        for i, t in enumerate(texts):
            n = sum(len(p.findall(t)) for p in _PATTERNS[fam])
            if n:
                per_page[i + 1] = n
        score = sum(per_page.values())
        if score >= MIN_SCORE or example_target:
            label, goal, _ = FAMILIES[fam]
            found.append({"family": fam, "label": label, "goal": goal, "score": score,
                          "pages": [p for p, _ in per_page.most_common(max_pages)], "supported": fam in SUPPORTED})
    if found:
        top = max(candidate["score"] for candidate in found)
        found = [d for d in found if d["score"] >= MIN_SHARE_OF_TOP * top]
        title = normalize(doc.title)
        found.sort(key=lambda d: (any(p.search(title) for p in _PATTERNS[d["family"]]), d["score"]),
                   reverse=True)
    return found
