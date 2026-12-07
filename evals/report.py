"""Summarize fixture agreement and record unexpected outcomes."""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path


def summarize(records: list[dict]) -> dict:
    by_label = Counter(r["label"] or "none" for r in records)
    by_verdict = Counter(r["verdict"] or "none" for r in records)
    by_category = Counter(r["category"] for r in records)

    fixture_passes = sum(r["correct"] for r in records)
    labeled = [r for r in records if r["expected_label"] is not None]
    label_matches = sum(r["label"] == r["expected_label"] for r in labeled)
    failures = [
        r for r in records
        if not r["correct"]
    ]

    return {
        "n_tasks": len(records),
        "fixture_passes": fixture_passes,
        "counts_by_label": dict(by_label),
        "counts_by_verdict": dict(by_verdict),
        "counts_by_category": dict(by_category),
        "label_accuracy": {
            "correct": label_matches,
            "denominator": len(labeled),
            "value": round(label_matches / len(labeled), 4) if labeled else None,
        },
        "failures": [
            {
                "task_id": r["task_id"],
                "verdict": r["verdict"],
                "label": r["label"],
                "final_step": r["final_step"],
            }
            for r in failures
        ],
    }


def write_outputs(records: list[dict], summary: dict, outdir: Path) -> None:
    outdir.mkdir(parents=True, exist_ok=True)

    (outdir / "records.json").write_text(
        json.dumps({"records": records, "summary": summary}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    with open(outdir / "records.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    lines = [
        "# C pipeline summary (fixtures)",
        "",
        f"- tasks run: {summary['n_tasks']}",
        f"- verdict and label agreement: {summary['fixture_passes']}/{summary['n_tasks']}",
        f"- label accuracy: {summary['label_accuracy']['correct']}/{summary['label_accuracy']['denominator']}",
        f"- counts by label: {summary['counts_by_label']}",
        f"- counts by verdict: {summary['counts_by_verdict']}",
        f"- counts by category: {summary['counts_by_category']}",
        "- unexpected outcomes: " + (json.dumps(summary["failures"]) if summary["failures"] else "none"),
        "",
    ]
    (outdir / "summary.md").write_text("\n".join(lines), encoding="utf-8")
