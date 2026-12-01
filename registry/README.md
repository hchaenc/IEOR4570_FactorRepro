# registry/

- `methods.yaml` — **C owns.** Matching rules, aliases, required fields per
  method, construction templates (column patterns -> signed legs), and the
  reference-comparison tolerance. Read by `compatibility.py` and `compiler.py`.
- `datasets.yaml`, `constructions.yaml` — **A owns** (tasks A1/A2): what each
  downloaded file contains and which calculation functions exist. C does not
  edit them. A builds `DataCapability` objects from each dataset's `capability`
  block in `factorrepro/engine/capability.py`; C's checks run on them unchanged.
