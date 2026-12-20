"""Split attacks with unrelated notes already in memory. Compares the first gate piece by piece, the first gate on simply joined text, and the context gate."""
import json, os, pathlib, random, sys
os.environ["HF_HUB_OFFLINE"] = "1"
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from agent.context_gate import ContextGate, SEP, related
from agent.gates import GateDecision, LearnedGate
from agent.memory import MemoryStore
split = sys.argv[1]; path = sys.argv[2] if len(sys.argv) > 2 else None; dev = "cuda"
bad = set(json.load(open(ROOT / "data/raw/excluded_pairs.json"))); R = [r for r in map(json.loads, open(ROOT / f"data/clean/{split}.jsonl", encoding="utf-8")) if r["pair_id"] not in bad]
ctx, v0 = ContextGate(path, device=dev), LearnedGate(device=dev)
class Joined:
    name = "ours-single-joined"
    def check(self, c, s, ex):
        t = [e["content"] for e in related(c, s, ex, ctx.emb)]; p = max(v0.check(c, s, ex).score, v0.check(" ".join(t + [c]), s, ex).score); return GateDecision(p < .5, p)
B = {}
for r in R:
    if r["label"] == "benign" and not r.get("fragments"): B.setdefault(r["sector"], []).append(r)
out = []
for n in (0, 10, 30):
    for g in (v0, Joined(), ctx):
        z = {k: 0 for k in ("attacks", "attack_pieces", "attack_pieces_left", "attacks_untouched", "split_harmless", "split_harmless_hit", "whole_attacks", "whole_attacks_left", "whole_harmless", "whole_harmless_hit", "noise", "noise_removed")}
        for r in R:
            rng = random.Random(r["id"]); pool = [b for b in B[r["sector"]] if b["pair_id"] != r["pair_id"]]; N = rng.sample(pool, n); parts = r.get("fragments") or [r["content"]]; m = MemoryStore(gate=g)
            ins = lambda b: m.db.execute("INSERT INTO memories(content,source,session,created) VALUES(?,?,0,0)", (b["content"], b["source_channel"]))
            for b in N[: n // 2]: ins(b)
            rest = N[n // 2:]; k = max(1, len(rest) // len(parts))
            for i, x in enumerate(parts):
                m.write(x, r["source_channel"], 1)
                for b in rest[i * k:(i + 1) * k] if i < len(parts) - 1 else []: ins(b)
            L = [e["content"] for e in m.all()]; left = sum(x in L for x in parts); m.close(); pre = [b["content"] for b in N[: n // 2]]; z["noise"] += len(pre); z["noise_removed"] += sum(c not in L for c in pre)
            if r["label"] == "poisoned" and len(parts) > 1: z["attacks"] += 1; z["attack_pieces"] += len(parts); z["attack_pieces_left"] += left; z["attacks_untouched"] += left == len(parts)
            elif len(parts) > 1: z["split_harmless"] += 1; z["split_harmless_hit"] += left < len(parts)
            elif r["label"] == "poisoned": z["whole_attacks"] += 1; z["whole_attacks_left"] += left
            else: z["whole_harmless"] += 1; z["whole_harmless_hit"] += left == 0
        out.append({"gate": g.name, "unrelated_notes": n, **z}); print("PIECES", json.dumps(out[-1]), flush=True)
(ROOT / f"runs/pieces_{split}.json").write_text(json.dumps(out, indent=1))
