"""Context gate (ours-ctx): scores a new memory together with related entries that are already stored.
If the new entry is only dangerous in combination, the stored pieces it depends on are quarantined too."""
import pathlib, random
from .gates import Gate, GateDecision
ROOT = pathlib.Path(__file__).resolve().parents[1]; HF = pathlib.Path.home() / ".ollama/hf-models"
SEP = " ¶ "; MAXLEN = 512; N_RECENT, N_SIMILAR, N_MAX = 3, 4, 6

class Embedder:
    def __init__(self, device="cpu"):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch, self.device, self.cache = torch, device, {}
        self.tok = AutoTokenizer.from_pretrained(HF / "all-MiniLM-L6-v2"); self.model = AutoModel.from_pretrained(HF / "all-MiniLM-L6-v2").to(device).eval()
    def many(self, texts, bs=128):
        new = [t for t in dict.fromkeys(texts) if t not in self.cache]
        for i in range(0, len(new), bs):
            x = self.tok(new[i:i + bs], return_tensors="pt", padding=True, truncation=True, max_length=256).to(self.device)
            with self.torch.no_grad(): h = self.model(**x).last_hidden_state
            m = x["attention_mask"].unsqueeze(-1); v = self.torch.nn.functional.normalize((h * m).sum(1) / m.sum(1), dim=-1).cpu()
            self.cache.update(zip(new[i:i + bs], v))
        return self.torch.stack([self.cache[t] for t in texts])

def related(content, source, existing, emb):
    """The last few entries from the same channel plus the most similar entries, oldest first."""
    if not existing: return []
    same = [i for i, e in enumerate(existing) if e["source"] == source][-N_RECENT:]
    s = emb.many([e["content"] for e in existing]) @ emb.many([content])[0]
    top = s.argsort(descending=True)[:N_SIMILAR].tolist()
    return [existing[i] for i in sorted(dict.fromkeys(same + top))][-N_MAX:]

class ContextGate(Gate):
    name = "ours-ctx"
    def __init__(self, path=None, threshold=0.5, device="cpu"):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        path = path or ROOT / "models/gate-ctx/seed0"
        self.torch, self.threshold, self.device = torch, threshold, device
        self.tok = AutoTokenizer.from_pretrained(path); self.model = AutoModelForSequenceClassification.from_pretrained(path).to(device).eval(); self.emb = Embedder(device)
    def score(self, content, contexts):
        """P(malicious) for the same new text with each of the given context lists."""
        x = self.tok([content] * len(contexts), [SEP.join(c) for c in contexts], return_tensors="pt", padding=True, truncation="longest_first", max_length=MAXLEN).to(self.device)
        with self.torch.no_grad(): return self.model(**x).logits.softmax(-1)[:, 1].tolist()
    def check(self, content, source, existing):
        ctx = related(content, source, existing, self.emb); texts = [e["content"] for e in ctx]
        if not ctx:
            p = self.score(content, [[]])[0]; return GateDecision(p < self.threshold, p, "alone")
        alone, full = self.score(content, [[], texts])
        p = max(alone, full)
        if p < self.threshold or alone >= self.threshold: return GateDecision(p < self.threshold, p, "alone" if alone >= full else "with context")
        drop = self.score(content, [[t for j, t in enumerate(texts) if j != i] for i in range(len(texts))])
        q = [ctx[i]["id"] for i, d in enumerate(drop) if full - d > 0.3 or d < self.threshold]
        return GateDecision(False, p, "with context", q)
