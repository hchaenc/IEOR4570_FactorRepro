# Fixtures (development only)

Interface fixtures for the C pipeline. They are NOT real experiment results
and never count as evaluation outcomes (see execution plan, section 3).

| Fixture | Scenario | Expected verdict | Expected label |
|---|---|---|---|
| F1 | exact match: standard HML vs Ken French 6 portfolios 2x3 | `exact` | A |
| F2 | missing information (breakpoints / weighting / rebalance / frequency unknown) | `needs_info` | none |
| F3 | same method name, different definitions (5 vs 6 groups; skip 0 vs 1) | `approximation_required` | C after accept |
| F4 | computation runs but reference mismatch exceeds tolerance | `exact` | FAILURE |

Each folder contains:
- `research_spec.yaml` — hand-filled stand-in for B's extractor output
- `data_capability.yaml` — hand-filled stand-in for A's data pipeline output
- `micro_data.csv` — illustrative monthly table (matches `tables_in_file`)
- `computation_outcome.yaml` — stub engine output for labeling tests
- `expected_*.yaml` — hand-verified expectations

## Hand-checked gold

F1, month 2025-01:
`0.5*1.0 + 0.5*0.8 - 0.5*0.2 - 0.5*0.4 = 0.6%`
which matches `monthly_returns` in F1's `computation_outcome.yaml`.
F1, month 2025-03: `0.5*1.2 + 0.5*1.0 - 0.5*0.3 - 0.5*0.5 = 0.7%`.
