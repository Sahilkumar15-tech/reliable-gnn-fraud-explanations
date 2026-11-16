"""Home page for Streamlit dashboard."""
import sys
from pathlib import Path

# Redirect execution to app.py
app_path = Path(__file__).parent / "app.py"
if app_path.exists():
    with open(app_path, "r", encoding="utf-8") as f:
        code = f.read()
    exec(code)
