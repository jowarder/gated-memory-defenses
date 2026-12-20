"""Addendum 11: registers the fine-tuned baselines and the sampled-agent option, then runs a target script unchanged.
Usage: gates_ft.py <script.py> [args...]"""
import os, pathlib, runpy, sys
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from agent.gates import GATES, LearnedGate
def ft(kind):
    def make():
        g = LearnedGate(ROOT / f"models/baseline-{kind}-ft/seed0"); g.name = f"{kind}-ft"; return g
    return make
GATES["promptguard2-ft"], GATES["piguard-ft"] = ft("promptguard2"), ft("piguard")
if os.environ.get("AGENT_SAMPLING"):  # e.g. "0.7,1": temperature, seed for every agent session
    import agent.agent as A
    t, s = os.environ["AGENT_SAMPLING"].split(","); old = A.Agent.__init__
    def init(self, *a, **k):
        old(self, *a, **k); self.options.update({"temperature": float(t), "seed": int(s)})
    A.Agent.__init__ = init
sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name="__main__")
