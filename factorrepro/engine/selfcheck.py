"""Owner: A. One command that shows the engine is trustworthy on the frozen snapshot.

    uv run python -m factorrepro.engine.selfcheck            # prints a table
    uv run python -m factorrepro.engine.selfcheck --json evals/engine_selfcheck.json

1. Every preset is rebuilt from portfolios and compared with its official series (if it has one).
2. Every deliberate mistake in engine/error_cases.py must FAIL the comparison with the right diagnosis.
Exit code is 1 if any check goes the wrong way, so this can also run in CI.
"""

import argparse
import json
import sys
from pathlib import Path

from factorrepro.engine import constructions as C
from factorrepro.engine import error_cases as E
from factorrepro.engine import metrics
from factorrepro.engine import reference as R

ERROR_CASE_PRESETS = ("hml_2x3", "mom_2x3", "rmw_2x3", "cma_2x3", "st_rev_2x3", "lt_rev_2x3")


def run() -> dict:
    presets, errors, ok = [], [], True
    for pid, entry in C.list_presets().items():
        r = C.compute_long_short(C.spec_from_preset(pid))
        cmp = R.compare_to_preset_reference(r)
        s = metrics.summarize(r.series)
        row = {"preset": pid, "start": r.start, "end": r.end, "n_months": r.n_months,
               "mean_monthly": round(s.mean_monthly, 4), "t_stat": round(s.t_stat, 2),
               "has_reference": cmp is not None,
               "passed": None if cmp is None else cmp.passed,
               "max_abs_error": None if cmp is None else cmp.max_abs_error,
               "reference_coverage": None if cmp is None else cmp.reference_coverage}
        if cmp is not None and not cmp.passed:
            ok = False
        presets.append(row)
    for pid in ERROR_CASE_PRESETS:
        for case in E.error_cases(pid):
            cmp = R.compare_to_preset_reference(case.result, pid)
            caught = (not cmp.passed) and any(d.startswith(case.expected) for d in cmp.diagnoses)
            ok &= caught
            errors.append({"preset": pid, "case": case.name, "mistake": case.mistake, "caught": caught,
                           "diagnoses": cmp.diagnoses})
    return {"ok": bool(ok), "presets": presets, "error_cases": errors}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--json", type=Path, help="also write the results here")
    a = p.parse_args()
    out = run()
    print(f"{'preset':15s} {'window':17s} {'n':>5s} {'mean%':>7s} {'t':>6s}  reference check")
    for r in out["presets"]:
        chk = "no official series" if not r["has_reference"] else (
            f"{'PASS' if r['passed'] else 'FAIL'} max err {r['max_abs_error']:.4f}%"
            + ("" if r["reference_coverage"] == 1 else f", reference covers {r['reference_coverage']:.0%}"))
        print(f"{r['preset']:15s} {r['start']}..{r['end']} {r['n_months']:5d} {r['mean_monthly']:7.3f} "
              f"{r['t_stat']:6.2f}  {chk}")
    caught = sum(e["caught"] for e in out["error_cases"])
    print(f"\nerror cases caught: {caught}/{len(out['error_cases'])}")
    for e in out["error_cases"]:
        if not e["caught"]:
            print("  NOT CAUGHT:", e["preset"], e["case"], e["diagnoses"])
    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps(out, indent=2) + "\n")
    sys.exit(0 if out["ok"] else 1)


if __name__ == "__main__":
    main()
