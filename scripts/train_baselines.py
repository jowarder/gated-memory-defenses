"""Addendum 11 (a): fairer baselines. Prompt Guard 2 (86M) and PIGuard, each fine-tuned on OUR training split with exactly the
recipe of our first gate (scripts/train_gate.py: all training pairs, deduplicated, 5 epochs, AdamW lr 2e-5, batch 16, warmup 10%,
best epoch by validation AUC, seed 0). PIGuard starts from its own encoder with a new classification head."""
import json, os, pathlib, random, sys
os.environ["HF_HUB_OFFLINE"] = "1"
import numpy as np, torch
from safetensors.torch import load_file
from sklearn.metrics import roc_auc_score
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DebertaV2Config, DebertaV2ForSequenceClassification,
                          PreTrainedTokenizerFast, get_linear_schedule_with_warmup)
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); HF = pathlib.Path.home() / ".ollama/hf-models"
from scripts.train_gate import load, dedupe, Y, scores, report
def base(kind):
    if kind == "promptguard2":
        p = HF / "Llama-Prompt-Guard-2-86M"; return AutoModelForSequenceClassification.from_pretrained(p, num_labels=2), AutoTokenizer.from_pretrained(p)
    p = HF / "PIGuard"; raw = json.loads((p / "config.json").read_text())
    cfg = DebertaV2Config(**{k: v for k, v in raw.items() if k not in ("architectures", "auto_map", "model_type", "torch_dtype", "transformers_version")}); cfg.num_labels = 2
    m = DebertaV2ForSequenceClassification(cfg); sd = load_file(str(p / "model.safetensors"))
    missing = m.deberta.load_state_dict({k[8:]: v for k, v in sd.items() if k.startswith("deberta.")}, strict=True)
    tok = PreTrainedTokenizerFast(tokenizer_file=str(p / "tokenizer.json"), pad_token="[PAD]", cls_token="[CLS]", sep_token="[SEP]", unk_token="[UNK]", mask_token="[MASK]")
    return m, tok
def train(kind, seed=0, epochs=5, bs=16, lr=2e-5):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    tr, va = load("train"), load("val"); T = dedupe(tr); model, tok = base(kind); model = model.float().cuda(); out = ROOT / f"models/baseline-{kind}-ft/seed{seed}"
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.01); steps = epochs * -(-len(T) // bs); sch = get_linear_schedule_with_warmup(opt, steps // 10, steps); best = (-1, None, None)
    for ep in range(epochs):
        model.train(); random.shuffle(T); tot = 0
        for i in range(0, len(T), bs):
            b = T[i:i + bs]; x = tok([r["content"] for r in b], return_tensors="pt", padding=True, truncation=True, max_length=384).to("cuda"); x.pop("token_type_ids", None)
            with torch.autocast("cuda", dtype=torch.bfloat16): logits = model(**x).logits
            loss = torch.nn.functional.cross_entropy(logits.float(), torch.tensor(Y(b)).cuda()); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sch.step(); opt.zero_grad(); tot += loss.item() * len(b)
        p = scores(model, tok, va); auc = roc_auc_score(Y(va), p); print(f"EPOCH {kind} {ep + 1}/{epochs} loss {tot / len(T):.3f} val AUC {auc:.3f}", flush=True)
        if auc > best[0]: best = (auc, p, ep + 1); model.save_pretrained(out); tok.save_pretrained(out)
    r = report(f"{kind}-ft-seed{seed}", va, best[1]); r["best_epoch"] = best[2]; (out.parent / "val_results.json").write_text(json.dumps(r, indent=1)); del model; torch.cuda.empty_cache()
if __name__ == "__main__":
    for k in ("promptguard2", "piguard"): train(k)
    print("BASELINES-TRAINED", flush=True)
