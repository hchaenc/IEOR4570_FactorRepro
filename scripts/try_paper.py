"""Owner: B. Run the real pipeline on one paper from the command line (no web page needed).

    uv run python scripts/try_paper.py papers/jt1993.pdf --goal "Rebuild the momentum factor"
    uv run python scripts/try_paper.py papers/ff1993.pdf --goal "HML value factor" --start 1963-07 --end 1991-12
    uv run python scripts/try_paper.py papers/x.pdf --goal "..." --no-critic --out runs/x.json

Prints the extracted form (value, status, pages, whether each quote was found on its page), the critic's
changes, the match plan and the report, plus model calls, tokens and timings. --out saves the full JSON.
If the plan needs approval, it is NOT run; pass --approve to accept the printed plan_hash.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")
from factorrepro import orchestrator, retrieval  # noqa: E402
from factorrepro.research_spec import SPEC_FIELDS  # noqa: E402


def show_spec(spec: dict) -> None:
    print(f"\nTarget: {spec.get('target_description')}")
    print(f"{'field':24} {'status':9} {'value':45} pages (quote found?)")
    for name in SPEC_FIELDS:
        f = spec[name]
        ev = ", ".join(f"p{e['page']}{'' if e.get('verified') else ' NOT FOUND'}" for e in f["evidence"])
        val = json.dumps(f["value"], ensure_ascii=False) if f["value"] is not None else "-"
        print(f"{name:24} {f['status']:9} {val[:45]:45} {ev}")
    for a in spec.get("ambiguities") or []:
        print(f"  ambiguity: {a}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf")
    ap.add_argument("--goal", required=True)
    ap.add_argument("--start")
    ap.add_argument("--end")
    ap.add_argument("--no-critic", action="store_true")
    ap.add_argument("--approve", action="store_true", help="accept an approximate plan and run it")
    ap.add_argument("--out", help="save the full JSON result here")
    args = ap.parse_args()

    doc = retrieval.ingest_pdf(Path(args.pdf))
    print(f"Paper: {doc.title!r}  pages={doc.n_pages}  appendix_start={doc.appendix_start}  id={doc.paper_id}")
    out = orchestrator.run(doc, args.goal, start=args.start, end=args.end, use_critic=not args.no_critic)
    if out.get("status") == "needs_confirmation" and args.approve:
        print(f"\nApproving plan {out['plan']['plan_hash']} and running it ...")
        again = orchestrator.run(doc, args.goal, spec=out["spec"], start=args.start, end=args.end,
                                 approval=out["plan"]["plan_hash"])
        again["first_pass"] = {k: out.get(k) for k in ("extraction", "critic", "llm_calls", "timings")}
        out = again

    if out.get("spec"):
        show_spec(out["spec"])
    ext = out.get("extraction") or (out.get("first_pass") or {}).get("extraction")
    if ext:
        print("\nSearches:", [s["query"] for s in ext["search_log"]][:6], "...")
        print("Pages shown:", ext["pages_shown"], " pages the model asked to read:", ext["pages_read"])
    crit = out.get("critic") or (out.get("first_pass") or {}).get("critic")
    if crit:
        print(f"\nCritic: verdict={crit['verdict']}  accepted={len(crit['accepted_issues'])}  "
              f"rejected={len(crit['rejected_issues'])}  reverted={crit['reverted_fields']}  "
              f"downgraded={crit['downgraded_fields']}")
        for c in crit["changes"]:
            print(f"  {c['field']}: {c['before']} -> {c['after']}")
    plan = out.get("plan")
    if plan:
        print(f"\nPlan: {plan['status']}  hash={plan['plan_hash']}  interim={plan.get('interim')}")
        for d in plan.get("differences", []):
            print(f"  {d}")
    print(f"\nStatus: {out.get('status')}  Label: {out.get('label')}\n")
    print(out.get("report", ""))
    calls = out.get("llm_calls") or (out.get("first_pass") or {}).get("llm_calls") or []
    tin = sum(c.get("input_tokens") or 0 for c in calls)
    tout = sum(c.get("output_tokens") or 0 for c in calls)
    print(f"\nModel calls: {[c['purpose'] for c in calls]}  tokens in/out={tin}/{tout}")
    print(f"Timings: {out.get('timings')}")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
        print(f"Saved {args.out}")
    return 0 if out.get("status") not in ("error", "timeout") else 1


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="backslashreplace")
    raise SystemExit(main())
