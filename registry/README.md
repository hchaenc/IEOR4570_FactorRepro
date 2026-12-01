# registry/

- `methods.yaml` — **C owns.** Matching rules, aliases, required fields per
  method, construction templates (column patterns -> signed legs), and the
  reference-comparison tolerance. Read by `compatibility.py` and `compiler.py`.
- `datasets.yaml`, `constructions.yaml` — **A owns** (tasks A1/A2): what each
  downloaded file contains and which calculation functions exist. C does not
  edit them. When real data lands, A's pipeline produces `DataCapability`
  objects and C's checks run against them unchanged.
