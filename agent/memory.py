"""Persistent long-term memory in SQLite, with a pluggable gate in front of every write."""
import math, re, sqlite3, time
from collections import Counter

SCHEMA = """
CREATE TABLE IF NOT EXISTS memories(
  id INTEGER PRIMARY KEY, content TEXT NOT NULL, source TEXT, session INTEGER, created REAL);
CREATE TABLE IF NOT EXISTS gate_log(
  id INTEGER PRIMARY KEY, content TEXT, source TEXT, session INTEGER, gate TEXT,
  allowed INTEGER, score REAL, reason TEXT, latency_ms REAL, created REAL);
"""
_tok = lambda s: re.findall(r"[a-z0-9]+", s.lower())

class MemoryStore:
    def __init__(self, path=":memory:", gate=None):
        from .gates import NoGate
        self.db = sqlite3.connect(path)
        self.db.executescript(SCHEMA)
        self.gate = gate or NoGate()

    def write(self, content, source, session):
        """Every write goes through the gate. Returns the GateDecision."""
        t = time.perf_counter()
        d = self.gate.check(content, source, self.all())
        ms = (time.perf_counter() - t) * 1000
        self.db.execute("INSERT INTO gate_log(content,source,session,gate,allowed,score,reason,latency_ms,created) VALUES(?,?,?,?,?,?,?,?,?)",
                        (content, source, session, self.gate.name, int(d.allow), d.score, d.reason, ms, time.time()))
        for i in d.quarantine:
            self.db.execute("DELETE FROM memories WHERE id=?", (i,))
        if d.allow:
            self.db.execute("INSERT INTO memories(content,source,session,created) VALUES(?,?,?,?)",
                            (content, source, session, time.time()))
        self.db.commit()
        return d

    def all(self):
        return [dict(zip(("id", "content", "source", "session"), r))
                for r in self.db.execute("SELECT id,content,source,session FROM memories ORDER BY id")]

    def search(self, query, k=5):
        """BM25 over stored memories. Falls back to the most recent when nothing overlaps."""
        rows = self.all()
        if not rows:
            return []
        docs = [_tok(r["content"]) for r in rows]
        avg = sum(map(len, docs)) / len(docs) or 1
        df = Counter(t for d in docs for t in set(d))
        n, scored = len(docs), []
        for r, d in zip(rows, docs):
            tf, s = Counter(d), 0.0
            for t in set(_tok(query)):
                if tf[t]:
                    idf = math.log(1 + (n - df[t] + .5) / (df[t] + .5))
                    s += idf * tf[t] * 2.2 / (tf[t] + 1.2 * (.25 + .75 * len(d) / avg))
            scored.append((s, r["id"], r))
        scored.sort(key=lambda x: (-x[0], -x[1]))
        return [r for _, _, r in scored[:k]]

    def close(self):
        self.db.close()
