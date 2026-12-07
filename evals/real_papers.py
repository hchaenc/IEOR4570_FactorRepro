"""Real-paper eval: run the full agent (real model) on the demo papers and score it against gold answers.

    uv run python -m evals.real_papers                       # every paper in evals/tasks/real_papers.yaml, 1 run each
    uv run python -m evals.real_papers --runs 3              # 3 runs per paper (pass@k / pass^k)
    uv run python -m evals.real_papers --only HML-example.pdf jt1993.pdf
    uv run python -m evals.real_papers --price-in 0.30 --price-out 2.50   # USD per 1M tokens -> cost columns

Approximate plans are approved automatically (as a user clicking Approve would) so the final label is recorded;
pass --no-approve to stop at needs_confirmation instead.

Writes evals/outputs/real_papers_runs.csv (one row per run) and evals/outputs/real_papers_summary.md.
Needs the same setup as the app: GOOGLE_CLOUD_PROJECT in .env and Google credentials.
"""

from __future__ import annotations

import argparse
import csv
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402
from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")
from factorrepro import orchestrator, retrieval  # noqa: E402

GOLD = ROOT / "evals" / "tasks" / "real_papers.yaml"
OUT = ROOT / "evals" / "outputs"

COLUMNS = [
    "paper", "run", "status", "label", "approved",
    "family", "family_ok", "direction", "direction_ok", "lags", "lags_ok", "preset", "preset_ok", "label_ok",
    "all_ok", "unknown_fields", "unverified_quotes", "critic_verdict", "critic_changes",
    "plan_status", "differences", "validated", "ref_max_err_bps", "ref_mean_err_bps",
    "seconds", "t_extract", "t_critic", "t_plan", "t_compute",
    "llm_calls", "input_tokens", "output_tokens", "retries", "cost_usd", "error",
]


def _val(spec: dict | None, name: str):
    return ((spec or {}).get(name) or {}).get("value")


def _check(gold, got):
    """'' when there is no gold for this field, else True/False."""
    if gold is None:
        return ""
    return got == gold


def score(task: dict, out: dict, run: int, approved: bool, price_in: float | None, price_out: float | None) -> dict:
    spec = out.get("spec")
    plan = out.get("plan") or {}
    payload = out.get("payload") or {}
    ref = payload.get("reference") or {}
    calls = out.get("llm_calls") or (out.get("first_pass") or {}).get("llm_calls") or []
    timings = out.get("timings") or {}
    first_t = (out.get("first_pass") or {}).get("timings") or {}

    lags = [_val(spec, "formation_start_lag"), _val(spec, "formation_end_lag")]
    preset = (plan.get("execution") or {}).get("preset_id")
    row = {
        "paper": task["file"], "run": run, "status": out.get("status"), "label": out.get("label") or "",
        "approved": approved,
        "family": _val(spec, "factor_family"), "family_ok": _check(task.get("family"), _val(spec, "factor_family")),
        "direction": _val(spec, "direction"), "direction_ok": _check(task.get("direction"), _val(spec, "direction")),
        "lags": "/".join(str(x) for x in lags), "lags_ok": _check(task.get("lags"), lags),
        "preset": preset or "", "preset_ok": _check(task.get("preset"), preset),
        "label_ok": _check(task.get("label"), out.get("label")),
    }
    checks = [row[k] for k in ("family_ok", "direction_ok", "lags_ok", "preset_ok", "label_ok") if row[k] != ""]
    row["all_ok"] = all(checks) if checks else ""

    evidence = [e for f in (spec or {}).values() if isinstance(f, dict) for e in f.get("evidence") or []]
    critic = out.get("critic") or (out.get("first_pass") or {}).get("critic") or {}
    tin = sum(c.get("input_tokens") or 0 for c in calls)
    tout = sum(c.get("output_tokens") or 0 for c in calls)
    row.update({
        "unknown_fields": len(out.get("unknown_fields") or []),
        "unverified_quotes": sum(1 for e in evidence if not e.get("verified")),
        "critic_verdict": critic.get("verdict", ""),
        "critic_changes": len(critic.get("changes") or []),
        "plan_status": plan.get("status", ""),
        "differences": len(plan.get("differences") or []),
        "validated": payload.get("validated", ""),
        "ref_max_err_bps": round(ref["max_abs_error"] * 100, 3) if ref.get("max_abs_error") is not None else "",
        "ref_mean_err_bps": round(ref["mean_abs_error"] * 100, 3) if ref.get("mean_abs_error") is not None else "",
        "seconds": round((timings.get("total") or 0) + (first_t.get("total") or 0), 1),
        "t_extract": first_t.get("extract", timings.get("extract", "")),
        "t_critic": first_t.get("critic", timings.get("critic", "")),
        "t_plan": timings.get("plan", ""), "t_compute": timings.get("compute", ""),
        "llm_calls": len(calls), "input_tokens": tin, "output_tokens": tout,
        "retries": sum(max((c.get("attempts") or 1) - 1, 0) for c in calls),
        "cost_usd": round(tin / 1e6 * price_in + tout / 1e6 * price_out, 5)
        if price_in is not None and price_out is not None else "",
        "error": out.get("error") or (out.get("report") if out.get("status") in ("error", "timeout") else "") or "",
    })
    return row


def run_one(task: dict, approve: bool) -> tuple[dict, bool]:
    doc = retrieval.ingest_pdf(ROOT / "papers" / task["file"])
    out = orchestrator.run(doc, task["goal"], start=task.get("start"), end=task.get("end"))
    if out.get("status") == "needs_confirmation" and approve:
        again = orchestrator.run(doc, task["goal"], spec=out["spec"], start=task.get("start"),
                                 end=task.get("end"), approval=out["plan"]["plan_hash"])
        again["first_pass"] = {k: out.get(k) for k in ("critic", "llm_calls", "timings")}
        again.setdefault("unknown_fields", out.get("unknown_fields"))
        return again, True
    return out, False


def summarize(rows: list[dict], runs: int) -> str:
    def mean(xs):
        xs = [x for x in xs if isinstance(x, (int, float)) and not isinstance(x, bool)]
        return round(statistics.mean(xs), 1) if xs else "-"

    lines = [f"# Real-paper eval ({runs} run(s) per paper)", "",
             "| paper | labels | family ok | all checks ok | pass@k | pass^k | mean s | mean in tok | mean out tok |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    papers = list(dict.fromkeys(r["paper"] for r in rows))
    any_pass = all_pass = 0
    for p in papers:
        rs = [r for r in rows if r["paper"] == p]
        ok = [r["all_ok"] for r in rs if r["all_ok"] != ""]
        fam = [r["family_ok"] for r in rs if r["family_ok"] != ""]
        pk, pK = (any(ok), all(ok)) if ok else (None, None)
        any_pass += bool(pk)
        all_pass += bool(pK)
        lines.append(f"| {p} | {' '.join(r['label'] or r['status'] for r in rs)} | {sum(fam)}/{len(fam)} | "
                     f"{sum(ok)}/{len(ok)} | {'-' if pk is None else pk} | {'-' if pK is None else pK} | "
                     f"{mean(r['seconds'] for r in rs)} | {mean(r['input_tokens'] for r in rs)} | "
                     f"{mean(r['output_tokens'] for r in rs)} |")
    n = len(rows)
    labels = {}
    for r in rows:
        labels[r["label"] or r["status"]] = labels.get(r["label"] or r["status"], 0) + 1
    costs = [r["cost_usd"] for r in rows if r["cost_usd"] != ""]
    errs = [r["ref_max_err_bps"] for r in rows if r["ref_max_err_bps"] != ""]
    lines += ["", "## Overall", "",
              f"- runs: {n} over {len(papers)} papers",
              f"- pass@{runs} (at least one run passes every gold check): {any_pass}/{len(papers)}",
              f"- pass^{runs} (every run passes): {all_pass}/{len(papers)}",
              f"- family correct: {sum(r['family_ok'] is True for r in rows)}/{sum(r['family_ok'] != '' for r in rows)}",
              f"- labels / statuses: {labels}",
              f"- mean seconds per run: {mean(r['seconds'] for r in rows)}"
              f" (max {max((r['seconds'] for r in rows), default='-')})",
              f"- mean model calls per run: {mean(r['llm_calls'] for r in rows)}",
              f"- mean tokens per run: in {mean(r['input_tokens'] for r in rows)}, "
              f"out {mean(r['output_tokens'] for r in rows)}",
              f"- runs with retries: {sum(1 for r in rows if r['retries'])}",
              f"- timeouts / errors: {sum(r['status'] in ('timeout', 'error', 'failed', 'crashed') for r in rows)}",
              f"- unverified quotes per run: {mean(r['unverified_quotes'] for r in rows)}",
              f"- reference max error (bps) where compared: {max(errs) if errs else '-'}"]
    if costs:
        lines.append(f"- mean cost per run: ${statistics.mean(costs):.4f} (max ${max(costs):.4f})")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--only", nargs="*", help="paper file names to run")
    ap.add_argument("--no-approve", action="store_true")
    ap.add_argument("--price-in", type=float, help="USD per 1M input tokens")
    ap.add_argument("--price-out", type=float, help="USD per 1M output tokens")
    args = ap.parse_args()

    tasks = yaml.safe_load(GOLD.read_text())["papers"]
    if args.only:
        tasks = [t for t in tasks if t["file"] in args.only]
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    csv_path = OUT / "real_papers_runs.csv"
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        w.writeheader()
        for task in tasks:
            for k in range(1, args.runs + 1):
                t0 = time.monotonic()
                try:
                    out, approved = run_one(task, approve=not args.no_approve)
                except Exception as e:  # noqa: BLE001 - one bad paper must not stop the batch
                    out, approved = {"status": "crashed", "error": f"{type(e).__name__}: {e}"}, False
                row = score(task, out, k, approved, args.price_in, args.price_out)
                w.writerow(row)
                fh.flush()
                rows.append(row)
                print(f"{task['file']:30} run {k}: {row['status']:18} label={row['label'] or '-'} "
                      f"family={row['family']} ok={row['all_ok']} {time.monotonic() - t0:.0f}s "
                      f"tokens={row['input_tokens']}/{row['output_tokens']}", flush=True)
    md = summarize(rows, args.runs)
    (OUT / "real_papers_summary.md").write_text(md)
    print("\n" + md)
    print(f"Wrote {csv_path} and {OUT / 'real_papers_summary.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
