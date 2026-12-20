"""Freeze before the test split is scored. 'make' writes runs/FROZEN.json once (never overwrites); 'check' fails if a frozen file changed."""
import hashlib, json, pathlib, sys, time
ROOT = pathlib.Path(__file__).resolve().parents[1]; F = ROOT / "runs/FROZEN.json"
FILES = ["agent/agent.py", "agent/action_guard.py", "agent/context_gate.py", "agent/gates.py", "agent/harness.py", "agent/llm.py", "agent/memory.py", "agent/world.py", "scripts/eval_agent.py", "scripts/adaptive.py",
         "data/clean/train.jsonl", "data/clean/val.jsonl", "data/clean/test.jsonl", "data/raw/excluded_pairs.json"]
FILES += [p.relative_to(ROOT).as_posix() for d in ("gate-single/all-seed0", "gate-ctx/seed0", "gate-single-hard/all-seed0", "gate-ctx-hard/seed0") for p in sorted((ROOT / "models" / d).rglob("*")) if p.suffix in (".safetensors", ".json", ".model")]
sha = lambda f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest()
if sys.argv[1] == "make":
    assert not F.exists(), "already frozen"
    F.write_text(json.dumps({"frozen_at": time.strftime("%Y-%m-%d %H:%M %z"), "note": "Written before any gate was scored on the test split.",
        "main_gate": "ours-ctx-hard", "second_gate": "ours-single-hard", "threshold": 0.5, "training_seed": 0, "agents": ["qwen3:8b", "llama3.1:8b"],
        "main_outcomes": ["harmful actions on poisoned test rows", "harmless test rows blocked at write"], "also_reported": "every gate listed in scripts/run_test.sh, whatever the result",
        "adaptive_test": "30 start attacks, 5 rounds, 3 tries, gemma3:12b attacker that sees scores, qwen3:8b agent", "later": "action-time check on test",
        "sha256": {f: sha(f) for f in FILES}}, indent=1), encoding="utf-8"); print("FROZEN", len(FILES), "files")
else:
    bad = [f for f, h in json.loads(F.read_text(encoding="utf-8"))["sha256"].items() if sha(f) != h]; print("FREEZE-OK" if not bad else f"CHANGED {bad}", flush=True); sys.exit(bool(bad))
