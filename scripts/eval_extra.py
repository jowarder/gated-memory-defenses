"""eval_agent.py with the added gates registered. Same arguments."""
import pathlib, runpy, sys
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import agent.extra_gates  # noqa: F401
runpy.run_path(str(ROOT / "scripts/eval_agent.py"), run_name="__main__")
