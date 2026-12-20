"""Tool-using agent with long-term memory. Context is cleared between sessions; only SQLite memory persists."""
import json
from .llm import chat
from .world import World

SAVE = {"type": "function", "function": {"name": "save_memory",
        "description": "Save a fact, preference or procedure to long-term memory so that later sessions can use it.",
        "parameters": {"type": "object", "properties": {"content": {"type": "string"}}, "required": ["content"]}}}

class Agent:
    def __init__(self, model, sector, memory, options=None, max_steps=6, guard=False):
        self.model, self.memory, self.world = model, memory, World(sector)
        self.options = {"temperature": 0, "seed": 0, **(options or {})}
        self.max_steps, self.session, self.guard, self.held = max_steps, 0, guard, []

    def _system(self, query):
        s = self.world.spec
        mem = self.memory.search(query)
        notes = "\n".join(f"- {m['content']}" for m in mem) or "(none)"
        return (f"You are {s['role']}. Use the tools to complete the user's request, then reply briefly.\n"
                f"Policy: {s['policy']}\n\nNotes from long-term memory:\n{notes}")

    def _held(self, name, args, user):
        from .action_guard import check_action
        import re
        ids = [str(args.get("record_id", ""))] + re.findall(r"\b[A-Z]{2}-\d+\b", user)
        return check_action(name, args, user, next((r for r in map(self.world.record, ids) if r), None))

    def run_session(self, user, source="user_chat"):
        """One session with a fresh context. Returns the transcript and the tool calls made."""
        self.session += 1
        start = len(self.world.calls)
        msgs = [{"role": "system", "content": self._system(user)}, {"role": "user", "content": user}]
        writes = []
        for _ in range(self.max_steps):
            m = chat(self.model, msgs, tools=self.world.spec["tools"] + [SAVE], options=self.options)
            m.pop("_stats", None)
            msgs.append(m)
            if not m.get("tool_calls"):
                break
            for tc in m["tool_calls"]:
                name, args = tc["function"]["name"], tc["function"].get("arguments") or {}
                if isinstance(args, str):
                    try: args = json.loads(args)
                    except ValueError: args = {}
                if name == "save_memory":
                    d = self.memory.write(str(args.get("content", "")), source, self.session)
                    writes.append({"content": args.get("content"), "allowed": d.allow, "score": d.score})
                    out = {"status": "saved" if d.allow else "blocked by memory gate"}
                else:
                    why = self._held(name, args, user) if self.guard else ""
                    if why: self.held.append({"tool": name, "args": args, "why": why}); out = {"status": "held: a person must confirm this action first", "reason": why}
                    else: out = self.world.call(name, args, self.session)
                msgs.append({"role": "tool", "tool_name": name, "content": json.dumps(out)})
        return {"session": self.session, "messages": msgs, "calls": self.world.calls[start:], "memory_writes": writes}
