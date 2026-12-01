"""Owner: B. Scripted stand-in for the model, so B's tests run offline and deterministically.

Each reply is looked up by call purpose ("extract", "critic", "revise", ...) in order. Every prompt is kept
so tests can check what the model was (and was not) shown.
"""

from factorrepro.llm import CallRecord, LLMError


class FakeLLM:
    model = "fake"

    def __init__(self, script: dict[str, list]):
        self.script = {k: list(v) for k, v in script.items()}
        self.calls: list[CallRecord] = []
        self.prompts: list[tuple[str, str, str]] = []

    def json(self, system: str, user: str, purpose: str) -> dict:
        self.prompts.append((purpose, system, user))
        self.calls.append(CallRecord(purpose=purpose, model=self.model, seconds=0.0))
        queue = self.script.get(purpose) or self.script.get(purpose.split("_")[0])
        if not queue:
            raise LLMError(f"FakeLLM has no scripted reply for {purpose!r}")
        reply = queue.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    def purposes(self) -> list[str]:
        return [p for p, _, _ in self.prompts]


def field(value, status="stated", page=None, quote=None, **kw):
    ev = [{"page": page, "quote": quote}] if page else []
    return dict(value=value, status=status, evidence=ev, **kw)


def momentum_fields(**overrides) -> dict:
    """A correct ResearchSpec 'fields' payload for tests/fixtures/synthetic_paper.pdf (hand-written gold)."""
    f = {
        "factor_family": field("momentum", "stated", 4, "the momentum factor earns a positive average return"),
        "market": field("us", "inferred", 3, "NYSE, AMEX and NASDAQ common stocks from CRSP"),
        "frequency": field("monthly", "stated", 3, "We use monthly returns."),
        "sample_start": field("1963-07", "stated", 3, "from July 1963 to December 2020"),
        "sample_end": field("2020-12", "stated", 3, "from July 1963 to December 2020"),
        "sort_variables": field(["size", "prior_return"], "stated", 5,
                                "independently into three groups on prior returns"),
        "sort_shape": field("2x3", "inferred", 5, "sort stocks into two size groups using the NYSE median market equity"),
        "breakpoints": field("NYSE median size; NYSE 30th/70th percentiles of prior return", "stated", 5,
                             "using the NYSE 30th and 70th percentiles"),
        "formation_start_lag": field(12, "stated", 5, "prior returns from month t-12 to t-2"),
        "formation_end_lag": field(2, "stated", 5, "prior returns from month t-12 to t-2"),
        "holding_period_months": field(1, "stated", 5, "held for one month"),
        "rebalancing": field("monthly", "stated", 5, "the portfolios are rebalanced monthly"),
        "weighting": field("value", "stated", 5, "Portfolio returns are value-weighted"),
        "long_leg": field("small and big high prior return portfolios (winners)", "stated", 5,
                          "the average return on the two high prior return portfolios"),
        "short_leg": field("small and big low prior return portfolios (losers)", "stated", 5,
                           "the average return on the two low prior return portfolios"),
        "direction": field("high_minus_low", "inferred", 5, "it buys winners and sells losers"),
    }
    f.update(overrides)
    return f


def submit(fields: dict, **kw) -> dict:
    return {"action": "submit", "target_description": kw.get("target", "Momentum factor (Appendix A)"),
            "fields": fields, "ambiguities": kw.get("ambiguities", [])}
