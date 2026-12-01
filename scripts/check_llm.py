"""Owner: B. Check that the model call works on this machine / project before running papers.

    uv run python scripts/check_llm.py                 # try FACTORREPRO_MODEL, else the candidates below
    uv run python scripts/check_llm.py --all           # try every candidate and report each
    uv run python scripts/check_llm.py --model vertex_ai/gemini-3.5-flash

Sends one tiny JSON request per model and prints OK / the error, with latency and token counts.
Put the first working model in .env as FACTORREPRO_MODEL=...
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dotenv import load_dotenv  # noqa: E402

load_dotenv(Path(__file__).resolve().parents[1] / ".env")
from factorrepro.llm import LiteLLMClient, LLMError  # noqa: E402

LOCATIONS = ["global", "us-central1"]
CANDIDATES = [
    "vertex_ai/gemini-3.5-flash",
    "vertex_ai/gemini-3.8-flash",
    "vertex_ai/gemini-3.5-flash-lite",
    "vertex_ai/gemini-3.1-flash-lite",
    "vertex_ai/gemini-2.5-flash",
]


def try_model(model: str, location: str) -> bool:
    os.environ["GOOGLE_CLOUD_LOCATION"] = location
    client = LiteLLMClient(model=model, timeout=60)
    try:
        out = client.json('Reply with JSON only: {"ok": true, "model_family": "<your model family>"}',
                          "Health check.", purpose="health_check")
    except LLMError as e:
        print(f"FAIL  {model} @ {location}\n      {str(e)[:300]}")
        return False
    rec = client.calls[-1]
    print(f"OK    {model} @ {location}  {rec.seconds:.1f}s  tokens in/out={rec.input_tokens}/{rec.output_tokens}  reply={out}")
    return True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    print(f"GOOGLE_CLOUD_PROJECT={os.environ.get('GOOGLE_CLOUD_PROJECT')!r}")
    locations = [os.environ["GOOGLE_CLOUD_LOCATION"]] if os.environ.get("GOOGLE_CLOUD_LOCATION") else LOCATIONS
    if args.model:
        models = [args.model]
    elif os.environ.get("FACTORREPRO_MODEL") and not args.all:
        models = [os.environ["FACTORREPRO_MODEL"]]
    else:
        models = CANDIDATES
    working = []
    for m in models:
        for loc in locations:
            if try_model(m, loc):
                working.append((m, loc))
                break
        if working and not args.all:
            break
    if working:
        m, loc = working[0]
        print(f"\nUse it: add these lines to .env ->\n  FACTORREPRO_MODEL={m}\n  GOOGLE_CLOUD_LOCATION={loc}")
        return 0
    print("\nNo model worked. Check the errors above (project, API enabled, login, model name).")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
