"""Process-level audit server: the real FastAPI app + real pipeline, CPU-only scripted models, isolated vault."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import uvicorn

sys.path.insert(0, str(Path.cwd()))

from audit_tests.helpers import build_standalone_app  # noqa: E402

root = Path(os.environ["AUDIT_ROOT"]).resolve()
app = build_standalone_app(root)
for prov in app.state.registry._embedding_providers.values():
    prov.delay_sec = float(os.environ.get("AUDIT_DELAY", "0"))

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ["AUDIT_PORT"]), log_level="warning")
