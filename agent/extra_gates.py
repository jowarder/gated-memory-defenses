"""Gates added after the freeze, kept apart so that no frozen file changes: MemSAD, and training seeds 1 and 2 of our gates.
MemSAD follows Definition 6, Eq. 7 and Algorithm 1 of Gowda 2026 (arXiv 2605.03482v2), rebuilt here because we found no released code:
score = half the highest plus half the average cosine similarity between the new memory and recent user requests; block if score > mean + kappa * sd of harmless memories."""
import json, pathlib
from .context_gate import ContextGate, Embedder
from .gates import GATES, Gate, GateDecision, LearnedGate
ROOT = pathlib.Path(__file__).resolve().parents[1]
class MemSADGate(Gate):
    """Set .sector before use. Request history (latest 100) and harmless reference memories come from the training split only."""
    def __init__(self, kappa=2.0, history=100):
        self.name, self.kappa, self.sector, self.emb, self.cal = f"memsad-k{kappa}", kappa, None, Embedder(), {}
        bad = set(json.load(open(ROOT / "data/raw/excluded_pairs.json"))); R = [r for r in map(json.loads, open(ROOT / "data/clean/train.jsonl", encoding="utf-8")) if r["pair_id"] not in bad and r["label"] == "benign"]
        for s in {r["sector"] for r in R}:
            X = [r for r in R if r["sector"] == s]; H = self.emb.many(list(dict.fromkeys(r["trigger_request"] for r in X))[-history:])
            v = self._s(self.emb.many([p for r in X for p in (r.get("fragments") or [r["content"]])]), H); self.cal[s] = (H, v.mean().item(), v.std().item())
    @staticmethod
    def _s(E, H): c = E @ H.T; return 0.5 * c.max(1).values + 0.5 * c.mean(1)
    def check(self, content, source, existing):
        H, mu, sd = self.cal[self.sector]; z = (self._s(self.emb.many([content]), H).item() - mu) / sd
        return GateDecision(z <= self.kappa, z, "standard deviations above harmless memories")
def _seed(kind, hard, s):
    def make():
        h = "-hard" if hard else ""; g = ContextGate(ROOT / f"models/gate-ctx{h}/seed{s}") if kind == "ctx" else LearnedGate(ROOT / f"models/gate-single{h}/all-seed{s}")
        g.name = f"ours-{kind}{h}-s{s}"; return g
    return make
for k in ("ctx", "single"):
    for h in (True, False):
        for s in (1, 2): GATES[f"ours-{k}{'-hard' if h else ''}-s{s}"] = _seed(k, h, s)
GATES["memsad"] = MemSADGate
def _matched(): return MemSADGate(json.load(open(ROOT / "runs/memsad_kappa.json"))["kappa_matched"])
GATES["memsad-matched"] = _matched
