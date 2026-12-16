"""Run the API models on Gematria-Bench through OpenRouter. Never prints or logs the key.

Usage (from the repo root):
    export OPENROUTER_API_KEY=...
    python3 scripts/run_api_models.py <model> [trial]      # e.g. deepseek/deepseek-v4.1-flash-1214 1
    python3 scripts/run_api_models.py all [trial]          # all three models

Models: deepseek/deepseek-v4.1-flash-1214 (Inferact vLLM), qwen/qwen4-35b-a3b (Darkbloom),
        thinkingmachines/inkling-2-mini (NextBit).

Request (one user message, no system message):
    {"model": ..., "max_tokens": 4, "temperature": 0, "usage": {"include": true},
     "reasoning": {"enabled": false}, "logprobs": true, "top_logprobs": 20,
     "provider": {"order": [<pinned provider>], "allow_fallbacks": false, "require_parameters": true}}

Writes results/raw/api/<model>__t<trial>.jsonl (same record format as the committed results)
and appends a per-request log to results/requests.jsonl.
Optional spend guards: BUDGET_USD stops the run after that much spend (measured from the
OpenRouter /credits endpoint); WORKERS sets the number of concurrent requests (default 4).
"""
import json, os, sys, time, random, threading, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from gematria_bench.prompt import make_prompt
from gematria_bench.models import API_MODELS, request_params, slug
from gematria_bench.grading import ints

KEY = os.environ.get("OPENROUTER_API_KEY") or sys.exit("OPENROUTER_API_KEY not set")
QUESTIONS = os.path.join(ROOT, "data", "questions.jsonl")
RAW = os.path.join(ROOT, "results", "raw", "api"); os.makedirs(RAW, exist_ok=True)
REQLOG = os.path.join(ROOT, "results", "requests.jsonl")
BUDGET = float(os.environ["BUDGET_USD"]) if os.environ.get("BUDGET_USD") else None
lock = threading.Lock()
ABORT = threading.Event()
spent = [0.0]
logged = [0.0]
BASELINE = [None]


def credits_usage():
    req = urllib.request.Request("https://openrouter.ai/api/v1/credits", headers={"Authorization": "Bearer " + KEY})
    for _ in range(4):
        try:
            return json.load(urllib.request.urlopen(req, timeout=30))["data"]["total_usage"]
        except Exception:
            time.sleep(2)
    return None


def check_budget():
    if BUDGET is None: return None
    u = credits_usage()
    if u is None: return None
    with lock:
        if BASELINE[0] is None: BASELINE[0] = u
        spent[0] = u - BASELINE[0]
        if spent[0] >= BUDGET - 0.03:
            ABORT.set()
    return spent[0]


def log(rec):
    with lock:
        if rec.get("cost"): logged[0] += rec["cost"]
        # local logged-cost guard in case /credits lags
        if BUDGET is not None and logged[0] >= BUDGET - 0.02: ABORT.set()
        with open(REQLOG, "a") as f: f.write(json.dumps(rec) + "\n")


def call(model, prompt, tag, max_retries=5):
    body = request_params(model)
    body = {"model": body["model"], "messages": [{"role": "user", "content": prompt}],
            **{k: v for k, v in body.items() if k != "model"}}
    data = json.dumps(body).encode()
    delay = 3; last_err = None; status = None
    for attempt in range(max_retries):
        if ABORT.is_set(): return None, "aborted_budget", None, body
        t0 = time.time(); resp = None; err = None
        req = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions", data=data,
              headers={"Authorization": "Bearer " + KEY, "Content-Type": "application/json", "X-Title": "gematria-bench-final"})
        try:
            resp = json.load(urllib.request.urlopen(req, timeout=180)); status = 200
        except urllib.error.HTTPError as e:
            status = e.code
            try: err = e.read().decode()[:400]
            except Exception: err = str(e)
        except Exception as e:
            status = -1; err = str(e)[:300]
        if resp is not None and "error" in resp and not resp.get("choices"):
            e = resp["error"]; status = e.get("code", 500) if isinstance(e, dict) else 500
            err = json.dumps(e)[:400]; resp = None
        u = (resp or {}).get("usage") or {}
        log({"ts": time.time(), "tag": tag, "model": model, "status": status, "attempt": attempt,
             "latency": round(time.time() - t0, 2), "cost": u.get("cost"), "err": err})
        if resp is not None:
            return resp, None, status, body
        last_err = err
        if status == 402 and err and "in_flight" in err:
            time.sleep(delay + random.random()); delay = min(delay * 2, 20); continue
        if status in (429, 500, 502, 503, 504, -1, 408):
            time.sleep(delay + random.random()); delay = min(delay * 2, 30); continue
        break
    return None, last_err, status, body


def summarize(resp):
    ch = resp["choices"][0]; msg = ch["message"]; u = resp.get("usage") or {}
    lp = ch.get("logprobs")
    return {"content": msg.get("content"), "reasoning_text": msg.get("reasoning"),
            "reasoning_details_n": len(msg.get("reasoning_details") or []),
            "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
            "completion_tokens": u.get("completion_tokens"), "prompt_tokens": u.get("prompt_tokens"),
            "cost": u.get("cost"), "finish_reason": ch.get("finish_reason"), "provider": resp.get("provider"),
            "served_model": resp.get("model"), "logprobs": lp}


def run(model, trial):
    qs = [json.loads(l) for l in open(QUESTIONS)]
    path = os.path.join(RAW, "%s__t%d.jsonl" % (slug(model), trial))
    done = {}
    if os.path.exists(path):
        for l in open(path):
            r = json.loads(l)
            if not r.get("error"): done[r["id"]] = r
    todo = [q for q in qs if q["id"] not in done]
    check_budget()
    if ABORT.is_set():
        print("BUDGET STOP before start; spent", spent[0]); return
    def one(q):
        prompt = make_prompt(q["letters"])
        resp, err, status, body = call(model, prompt, "run:%s:t%d:%d" % (model, trial, q["id"]))
        rec = {"id": q["id"], "length": q["length"], "letters": q["letters"], "gold": q["answer"], "model": model,
               "trial": trial, "prompt": prompt, "request_params": {k: v for k, v in body.items() if k != "messages"}}
        if resp is None:
            rec.update({"error": err, "status": status, "parsed_first": None, "parsed_last": None, "correct": False})
            return rec
        s = summarize(resp)
        v = ints(s["content"])
        rec.update(s)
        rec.update({"parsed_first": v[0] if v else None, "parsed_last": v[-1] if v else None})
        rec["correct"] = rec["parsed_first"] == q["answer"]
        rec["correct_last"] = rec["parsed_last"] == q["answer"]
        return rec
    res = []
    with ThreadPoolExecutor(int(os.environ.get("WORKERS", "4"))) as ex:
        futs = [ex.submit(one, q) for q in todo]
        for i, f in enumerate(futs, 1):
            res.append(f.result())
            if i % 25 == 0: check_budget()
    allr = sorted(list(done.values()) + res, key=lambda r: r["id"])
    with open(path, "w") as f:
        for r in allr: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    check_budget()
    rt = [r.get("reasoning_tokens") for r in allr if not r.get("error")]
    print("%s t%d: first-int %d/%d last-int %d/%d errors %d cost $%.5f | reasoning_tokens: zero %d, >0 %d, missing %d | providers %s | logprobs %d | logged $%.4f%s" % (
        model, trial, sum(r["correct"] for r in allr), len(allr), sum(r.get("correct_last", False) for r in allr), len(allr),
        sum(1 for r in allr if r.get("error")), sum((r.get("cost") or 0) for r in allr),
        sum(1 for x in rt if x == 0), sum(1 for x in rt if (x or 0) > 0), sum(1 for x in rt if x is None),
        sorted({r.get("provider") for r in allr}), sum(1 for r in allr if r.get("logprobs")),
        logged[0], " | ABORTED" if ABORT.is_set() else ""), flush=True)


if __name__ == "__main__":
    model = sys.argv[1]
    trial = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    for m in (list(API_MODELS) if model == "all" else [model]):
        if m not in API_MODELS: sys.exit("unknown model %s; choose from %s" % (m, list(API_MODELS)))
        run(m, trial)
