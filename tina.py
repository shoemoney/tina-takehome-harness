"""Minimal client for Tina (a local Qwen4-35B-A3B behind an OpenAI-compatible API)."""
import json, os, time, urllib.request

URL = os.environ.get("TINA_URL", "http://localhost:8765/v1") + "/chat/completions"
MODEL = os.environ.get("TINA_MODEL", "Tina")


def chat(messages, think=0, max_tokens=6000, temperature=0.7, timeout=900, retries=3):
    """think: reasoning-token budget (0 = no reasoning). Returns dict(content, reasoning, usage, seconds)."""
    budget = think if isinstance(think, int) else {"off": 0, "low": 1500, "medium": 3000, "high": 6000}[think]
    body = {"model": MODEL, "messages": messages, "temperature": temperature, "max_tokens": max_tokens,
            "top_p": 0.9, "presence_penalty": 0.0,
            "chat_template_kwargs": {"reasoning_effort": "medium" if budget else "off", "enable_thinking": bool(budget)}}
    if budget:
        body["thinking_budget"] = budget
        body["max_tokens"] = max_tokens + budget
    err = None
    for attempt in range(retries):
        t = time.time()
        try:
            req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
            d = json.load(urllib.request.urlopen(req, timeout=timeout))
            m = d["choices"][0]["message"]
            return {"content": m.get("content") or "", "reasoning": m.get("reasoning_content") or "",
                    "usage": d.get("usage", {}), "finish": d["choices"][0].get("finish_reason"),
                    "seconds": round(time.time() - t, 1)}
        except Exception as e:  # network / server hiccup: back off and retry
            err = e
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"Tina unreachable: {err}")


if __name__ == "__main__":
    import sys, concurrent.futures as cf
    q = [{"role": "user", "content": "Is (x + 5) + (x << 3) equal to x * 9 + 5 for 32-bit wraparound integers? Answer yes/no with one sentence of proof."}]
    for th in (0, 800):
        r = chat(q, think=th, max_tokens=3000)
        u = r["usage"]
        print(th, r["seconds"], "s reasoning_chars", len(r["reasoning"]), "ctoks", u.get("completion_tokens"), "tps", u.get("generation_tokens_per_second"), "|", r["content"][:160].replace("\n", " "))
    big = [{"role": "user", "content": "Write a 600 word essay about schedulers."}]
    t = time.time()
    with cf.ThreadPoolExecutor(8) as ex:
        rs = list(ex.map(lambda _: chat(big, max_tokens=800), range(8)))
    tot = sum(r["usage"].get("completion_tokens", 0) for r in rs)
    print("8 parallel:", round(time.time() - t, 1), "s total tokens", tot, "agg tps", round(tot / (time.time() - t), 1))
