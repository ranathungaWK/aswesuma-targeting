"""Open both app pages headlessly with the model in models/ and fail on any error."""
import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
bad = False
at = AppTest.from_file(str(ROOT / "app" / "app.py"), default_timeout=180).run()
for page in ("Check a household", "Model and limits"):
    at.session_state["page"] = page
    at.run()
    errs = [e.value for e in at.exception]
    print(f"{page}: {'ok' if not errs else errs}")
    bad |= bool(errs)
sys.exit(1 if bad else 0)
