"""Minimal Ollama chat client (local server only)."""
import json, re, time, requests

URL = "http://127.0.0.1:11434/api/chat"

r_fatal = lambda e: e.startswith("ollama 4")  # wrong request: retrying cannot help

def chat(model, messages, tools=None, fmt=None, options=None, timeout=600, keep_alive="10m", think=False):
    body = {"model": model, "messages": messages, "stream": False, "keep_alive": keep_alive,
            "options": {"num_ctx": 8192, **(options or {})}}
    if model.startswith("qwen3"):
        body["think"] = think
    if tools:
        body["tools"] = tools
    if fmt:
        body["format"] = fmt
    for i in range(6):  # a busy or restarting server must never be scored as an agent or attack outcome
        try:
            r = requests.post(URL, json=body, timeout=timeout); err = None if r.status_code == 200 else f"ollama {r.status_code}: {r.text[:300]}"
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as e: err = f"ollama {type(e).__name__}"
        if err is None: break
        if r_fatal(err): raise RuntimeError(err)
        print(f"RETRY {i + 1} {err[:120]}", flush=True); time.sleep(10 * (i + 1))
    else:
        raise RuntimeError(err)
    d = r.json()
    msg = d["message"]
    msg["content"] = re.sub(r"<think>.*?</think>", "", msg.get("content") or "", flags=re.S).strip()
    msg["_stats"] = {k: d.get(k) for k in ("eval_count", "eval_duration", "prompt_eval_count", "total_duration", "done_reason")}
    return msg
