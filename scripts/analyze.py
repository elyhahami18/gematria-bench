"""Analyze the saved Gematria-Bench results (no API or GPU calls).

Re-grades every saved reply with the benchmark grading rule (first integer after stripping commas
== gold), recomputes gold answers from the letters, checks that the stored prompts match the
prompt template, and writes:
    results/tables/api_models.md      accuracy by length, format compliance, P(gold) from logprobs
    results/tables/looped_model.md    loop-count sweep (1-8 loops) and the empty-think header variant
    results/tables/loop_stats.md      paired exact McNemar tests between loop counts
    results/tables/results.json       machine-readable summary

Usage (from the repo root): python3 scripts/analyze.py
"""
import collections, json, math, os, re, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from gematria_bench.prompt import make_prompt
from gematria_bench.models import API_MODELS, request_params, slug
from gematria_bench.grading import ints, wilson

API_RAW = os.path.join(ROOT, "results", "raw", "api")
LOOP_RAW = os.path.join(ROOT, "results", "raw", "looped")
TAB = os.path.join(ROOT, "results", "tables"); os.makedirs(TAB, exist_ok=True)
QUESTIONS = {q["id"]: q for q in map(json.loads, open(os.path.join(ROOT, "data", "questions.jsonl")))}
VALUES = dict(zip("אבגדהוזחטי", range(1, 11)))
LENS = list(range(1, 11))
INT_ONLY = re.compile(r"^\s*\d+\s*$")
MODELS = [(m, API_MODELS[m]["name"]) for m in
          ["qwen/qwen4-35b-a3b", "deepseek/deepseek-v4.1-flash-1214", "thinkingmachines/inkling-2-mini"]]


def load(path):
    return [json.loads(l) for l in open(path)]


def check_gold(r):
    q = QUESTIONS[r["id"]]
    return (sum(VALUES[c] for c in q["letters"]) == q["answer"] == r["gold"] and q["letters"] == r["letters"])


# ---------------------------------------------------------------- API models
def lp_metrics(r):
    """Logprob metrics as in the original analysis (Qwen emits one digit per token, the others whole numbers)."""
    c = (r.get("logprobs") or {}).get("content") or []
    o = {"gen_first_logprob": None, "gold_first_status": None, "p_gold_first": None,
         "min_top20_prob": None, "gold_seq_prob": None, "gold_seq_status": None, "digit_tokenization": None}
    i = next((k for k, x in enumerate(c) if x["token"].strip() and not x["token"].startswith("<\uff5c")), None)
    if i is None:
        o["gold_first_status"] = "no_content_token"; return o
    pos = c[i]; top = pos.get("top_logprobs") or []
    o["gen_first_logprob"] = pos["logprob"]
    o["min_top20_prob"] = math.exp(min(x["logprob"] for x in top)) if top else None
    g = str(r["gold"])
    digit_level = r["model"] == "qwen/qwen4-35b-a3b"
    o["digit_tokenization"] = bool(digit_level)
    if not digit_level:
        ex = [x for x in top if x["token"].strip() == g]
        if ex:
            o.update(gold_first_status="exact_token_in_top20", p_gold_first=math.exp(max(x["logprob"] for x in ex)))
        else:
            o["gold_first_status"] = "missing_from_top20"
        return o
    fd = g[0]
    ex = [x for x in top if x["token"].strip() == fd]
    if ex:
        o.update(gold_first_status="first_digit_in_top20", p_gold_first=math.exp(max(x["logprob"] for x in ex)))
    else:
        o["gold_first_status"] = "first_digit_missing_from_top20"
    gen = [x for x in c[i:] if x["token"].strip() and not x["token"].startswith("<|")]
    s = ""; tot = 0.0; ok = True
    for x in gen:
        t = x["token"].strip()
        if not t.isdigit() or not g.startswith(s + t):
            ok = False; break
        s += t; tot += x["logprob"]
        if s == g: break
    if ok and s == g:
        o.update(gold_seq_prob=math.exp(tot), gold_seq_status="greedy_spelled_gold")
    elif ok and s and s != g:
        o["gold_seq_status"] = "prefix_matched_but_truncated"
    else:
        o["gold_seq_status"] = "greedy_diverged"
    return o


audit = collections.Counter()
res = {}
for m, name in MODELS:
    rows = load(os.path.join(API_RAW, "%s__t1.jsonl" % slug(m)))
    for r in rows:
        audit["api_rows"] += 1
        audit["api_gold_errors"] += not check_gold(r)
        audit["api_prompt_mismatch"] += r["prompt"] != make_prompt(r["letters"])
        audit["api_params_mismatch"] += r["request_params"] != request_params(m)
        stored = r["correct"]
        v = ints(r.get("content"))
        r["parsed_first"] = v[0] if v else None; r["parsed_last"] = v[-1] if v else None
        r["correct"] = (not r.get("error")) and r["parsed_first"] == r["gold"]
        audit["api_grade_disagreements"] += stored != r["correct"]
        r["correct_last"] = (not r.get("error")) and r["parsed_last"] == r["gold"]
        r["integer_only"] = bool(INT_ONLY.match(r.get("content") or ""))
        r["has_calc"] = bool(re.search(r"[+=*/]", r.get("content") or ""))
        r.update(lp_metrics(r))
    d = {"name": name, "n": len(rows), "errors": sum(1 for r in rows if r.get("error")),
         "providers": dict(collections.Counter(r.get("provider") for r in rows)),
         "reasoning_zero": sum(r.get("reasoning_tokens") == 0 for r in rows),
         "reasoning_pos": sum((r.get("reasoning_tokens") or 0) > 0 for r in rows),
         "reasoning_missing": sum(r.get("reasoning_tokens") is None for r in rows)}
    k = sum(r["correct"] for r in rows)
    d.update(correct=k, overall=k / len(rows), overall_ci=wilson(k, len(rows)),
             correct_last=sum(r["correct_last"] for r in rows))
    d["acc_by_len"] = {L: sum(r["correct"] for r in rows if r["length"] == L) for L in LENS}
    d["acc_by_len_last"] = {L: sum(r["correct_last"] for r in rows if r["length"] == L) for L in LENS}
    d["integer_only"] = sum(r["integer_only"] for r in rows)
    d["violations"] = len(rows) - d["integer_only"]
    d["calc"] = sum(r["has_calc"] for r in rows)
    d["violation_kinds"] = collections.Counter(ascii(r["content"]) for r in rows if not r["integer_only"]).most_common()
    d["gold_status"] = dict(collections.Counter(r["gold_first_status"] for r in rows))
    d["seq_status"] = dict(collections.Counter(r["gold_seq_status"] for r in rows if r["gold_seq_status"]))
    byL = {}
    for L in LENS:
        rr = [r for r in rows if r["length"] == L]
        found = lambda r: r["gold_first_status"] in ("exact_token_in_top20", "first_digit_in_top20")
        lb = [r["p_gold_first"] if found(r) else 0.0 for r in rr]
        ub = [r["p_gold_first"] if found(r) else (r["min_top20_prob"] or 0.0) for r in rr]
        seq = [r["gold_seq_prob"] or 0.0 for r in rr]
        byL[L] = {"n": len(rr), "found": sum(found(r) for r in rr),
                  "mean_p_gold_first_lb": float(sum(lb) / len(lb)), "mean_p_gold_first_ub": float(sum(ub) / len(ub)),
                  "mean_p_gold_seq_lb": float(sum(seq) / len(seq)) if any(r["digit_tokenization"] for r in rr) else None,
                  "seq_spelled_gold": sum(r["gold_seq_status"] == "greedy_spelled_gold" for r in rr),
                  "mean_p_generated_first": float(sum(math.exp(r["gen_first_logprob"]) for r in rr if r["gen_first_logprob"] is not None)
                                                  / sum(r["gen_first_logprob"] is not None for r in rr))}
    d["by_len"] = byL
    res[m] = d

T = ["# API models", "",
     "Accuracy by length (correct / 100, 1 trial, first integer after stripping commas)", "",
     "| Model | " + " | ".join(map(str, LENS)) + " | Overall (Wilson 95% CI) |", "|---|" + "---|" * 11]
for m, n in MODELS:
    d = res[m]
    T.append("| %s | " % n + " | ".join(str(d["acc_by_len"][L]) for L in LENS) + " | %d/1000 = %.1f%% [%.1f, %.1f] |" % (
        d["correct"], 100 * d["overall"], 100 * d["overall_ci"][0], 100 * d["overall_ci"][1]))
    if d["acc_by_len_last"] != d["acc_by_len"]:
        T.append("| %s (last integer) | " % n + " | ".join(str(d["acc_by_len_last"][L]) for L in LENS) + " | %d/1000 |" % d["correct_last"])
T += ["", "| Model | Provider(s) | reasoning_tokens == 0 | > 0 | missing | Integer-only replies | Violations | Replies with + = * / | Errors |",
      "|---|---|---|---|---|---|---|---|---|"]
for m, n in MODELS:
    d = res[m]
    T.append("| %s | %s | %d/%d | %d | %d | %d/1000 | %d | %d | %d |" % (n, ", ".join("%s (%d)" % kv for kv in d["providers"].items()),
             d["reasoning_zero"], d["n"], d["reasoning_pos"], d["reasoning_missing"], d["integer_only"], d["violations"], d["calc"], d["errors"]))
T.append("")
for m, n in MODELS:
    T.append("- %s non-integer replies: %s" % (n, ", ".join("%s x%d" % kv for kv in res[m]["violation_kinds"]) or "none"))

T += ["", "## P(gold) by length", "",
      "Missing from top-20: lower bound counts it as 0, upper bound as the smallest top-20 probability.", ""]
for m, n in MODELS:
    d = res[m]; b = d["by_len"]
    T.append("**%s**. Gold-token status: %s. Sequence status: %s\n" % (n, d["gold_status"], d["seq_status"] or "n/a (whole-number tokens)"))
    T.append("| Length | " + " | ".join(map(str, LENS)) + " |"); T.append("|---|" + "---|" * 10)
    T.append("| gold (first) token in top-20 (of 100) | " + " | ".join(str(b[L]["found"]) for L in LENS) + " |")
    T.append("| mean P(gold first token), lower bound | " + " | ".join("%.3f" % b[L]["mean_p_gold_first_lb"] for L in LENS) + " |")
    T.append("| mean P(gold first token), upper bound | " + " | ".join("%.3f" % b[L]["mean_p_gold_first_ub"] for L in LENS) + " |")
    if b[1]["mean_p_gold_seq_lb"] is not None:
        T.append("| mean P(full gold digit sequence), greedy matched prefix else 0 | " + " | ".join("%.3f" % b[L]["mean_p_gold_seq_lb"] for L in LENS) + " |")
        T.append("| greedy output spelled gold (of 100) | " + " | ".join(str(b[L]["seq_spelled_gold"]) for L in LENS) + " |")
    T.append("| mean P(generated first token) | " + " | ".join("%.3f" % b[L]["mean_p_generated_first"] for L in LENS) + " |")
    T.append("| accuracy (of 100) | " + " | ".join(str(d["acc_by_len"][L]) for L in LENS) + " |")
    T.append("")
open(os.path.join(TAB, "api_models.md"), "w").write("\n".join(T) + "\n")

# ---------------------------------------------------------------- looped model
def loop_grade(r):
    seg = r["gen_raw"].split("<|end_message|>")[0]
    mm = re.search(r"\d+", seg.replace(",", ""))
    return mm is not None and int(mm.group()) == r["gold"]


def loop_tables(runs, title):
    out = {"overall": {}, "by_len": {}, "pgold_by_len": {}, "errors": {}, "only_int": {}}
    lines = ["## " + title, "", "| Loops | " + " | ".join("L%d" % L for L in LENS) + " | Overall [95% CI] |", "|" + "---|" * 12]
    for N in runs:
        rs = runs[N]
        for r in rs:
            audit["loop_rows"] += 1
            audit["loop_gold_errors"] += not check_gold(r)
            audit["loop_grade_disagreements"] += loop_grade(r) != r["correct"]
        k = sum(r["correct"] for r in rs); lo, hi = wilson(k, len(rs))
        out["overall"][N] = {"acc": k / len(rs), "lo": lo, "hi": hi, "k": k, "n": len(rs),
                             "mean_p_gold": sum(r["p_gold"] for r in rs) / len(rs)}
        byl = {L: [r for r in rs if r["length"] == L] for L in LENS}
        out["by_len"][N] = {L: sum(r["correct"] for r in v) for L, v in byl.items()}
        out["pgold_by_len"][N] = {L: sum(r["p_gold"] for r in v) / len(v) for L, v in byl.items()}
        out["only_int"][N] = sum(r["only_int"] for r in rs) / len(rs)
        e = collections.Counter()
        for r in rs:
            if r["correct"]: e["correct"] += 1; continue
            pr, g = r["pred"], r["gold"]
            if pr is None: e["no_number"] += 1
            elif abs(pr - g) <= 2: e["off_by_1-2"] += 1
            elif abs(pr - g) <= 10: e["off_by_3-10"] += 1
            else: e["far"] += 1
        out["errors"][N] = dict(e)
        lines.append("| %d | " % N + " | ".join("%d" % out["by_len"][N][L] for L in LENS) + " | %.1f%% [%.1f, %.1f] |" % (100 * k / len(rs), 100 * lo, 100 * hi))
    lines += ["", "### Mean P(gold) (from the prompt-only forward pass) by length", "",
              "| Loops | " + " | ".join("L%d" % L for L in LENS) + " | mean |", "|" + "---|" * 12]
    for N in runs:
        lines.append("| %d | " % N + " | ".join("%.3f" % out["pgold_by_len"][N][L] for L in LENS) + " | %.3f |" % out["overall"][N]["mean_p_gold"])
    lines += ["", "### Error types", "", "| Loops | correct | off by 1-2 | off by 3-10 | far | no number | bare-integer replies |", "|---|---|---|---|---|---|---|"]
    for N in runs:
        e = out["errors"][N]
        lines.append("| %d | %d | %d | %d | %d | %d | %.0f%% |" % (N, e.get("correct", 0), e.get("off_by_1-2", 0), e.get("off_by_3-10", 0),
                                                                 e.get("far", 0), e.get("no_number", 0), 100 * out["only_int"][N]))
    return out, lines


S = {N: {r["id"]: r for r in load(os.path.join(LOOP_RAW, "single_N%d.jsonl" % N))} for N in range(1, 9)}
E3 = {r["id"]: r for r in load(os.path.join(LOOP_RAW, "emptythink_N3.jsonl"))}
loop_out, L1 = loop_tables({N: list(S[N].values()) for N in S}, "Accuracy by length x loops (n=100 per cell), answer-header prefill, batch size 1")
et_out, L2 = loop_tables({3: list(E3.values())}, "Empty-thinking-block header variant at 3 loops")
open(os.path.join(TAB, "looped_model.md"), "w").write(
    "# Looped model: thinkingmachines/TML-d24-varloop-research\n\n" + "\n".join(L1) + "\n\n" + "\n".join(L2) + "\n")


def binom_two_sided(b, c):
    n = b + c
    if n == 0: return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def mcnemar(A, B, ids=None):
    ids = ids or list(A)
    b = sum(A[i]["correct"] and not B[i]["correct"] for i in ids)
    c = sum(B[i]["correct"] and not A[i]["correct"] for i in ids)
    return b, c, binom_two_sided(b, c)


def acc(D, ids=None):
    ids = ids or list(D); return sum(D[i]["correct"] for i in ids) / len(ids)


L1ids = [i for i in S[1] if S[1][i]["length"] == 1]
L2p = [i for i in S[1] if S[1][i]["length"] >= 2]
P = ["# Looped model: paired exact McNemar tests (batch size 1)", "", "## Adjacent loop counts", "",
     "| pair | acc A | acc B | A right/B wrong | A wrong/B right | p (all 1000) | p (length 1 only) | p (length>=2) |",
     "|---|---|---|---|---|---|---|---|"]
for a in range(1, 8):
    b, c, p = mcnemar(S[a], S[a + 1]); _, _, p1 = mcnemar(S[a], S[a + 1], L1ids); _, _, p2 = mcnemar(S[a], S[a + 1], L2p)
    P.append("| %d vs %d | %.1f%% | %.1f%% | %d | %d | %.4f | %.4f | %.4f |" % (a, a + 1, 100 * acc(S[a]), 100 * acc(S[a + 1]), b, c, p, p1, p2))
best = max(S, key=lambda N: acc(S[N]))
P += ["", "Best loop count = %d. Other comparisons:" % best, "",
      "| pair | acc A | acc B | A right/B wrong | A wrong/B right | p |", "|---|---|---|---|---|---|"]
for a, bN in [(1, best), (1, 8), (3, 8), (3, 5), (2, 3)]:
    b, c, p = mcnemar(S[a], S[bN])
    P.append("| %d vs %d | %.1f%% | %.1f%% | %d | %d | %.2g |" % (a, bN, 100 * acc(S[a]), 100 * acc(S[bN]), b, c, p))
b, c, p = mcnemar(S[3], E3)
P += ["", "## Header variant at 3 loops: answer header vs empty thinking block + answer header", "",
      "| acc answer header | acc empty-think variant | only header correct | only variant correct | p |", "|---|---|---|---|---|",
      "| %.1f%% | %.1f%% | %d | %d | %.4f |" % (100 * acc(S[3]), 100 * acc(E3), b, c, p)]
open(os.path.join(TAB, "loop_stats.md"), "w").write("\n".join(P) + "\n")

summary = {
    "api": {res[m]["name"]: {"correct": res[m]["correct"], "n": res[m]["n"], "acc_pct": round(100 * res[m]["overall"], 1),
                             "wilson95_pct": [round(100 * x, 1) for x in res[m]["overall_ci"]],
                             "correct_by_length": [res[m]["acc_by_len"][L] for L in LENS]} for m, _ in MODELS},
    "looped": {str(N): {"correct": loop_out["overall"][N]["k"], "acc_pct": round(100 * loop_out["overall"][N]["acc"], 1),
                        "wilson95_pct": [round(100 * loop_out["overall"][N]["lo"], 1), round(100 * loop_out["overall"][N]["hi"], 1)],
                        "correct_by_length": [loop_out["by_len"][N][L] for L in LENS]} for N in S},
    "looped_emptythink_3": {"correct": et_out["overall"][3]["k"], "acc_pct": round(100 * et_out["overall"][3]["acc"], 1)},
    "audit": dict(audit),
}
json.dump(summary, open(os.path.join(TAB, "results.json"), "w"), indent=1, ensure_ascii=False)

print(open(os.path.join(TAB, "api_models.md")).read())
print(open(os.path.join(TAB, "looped_model.md")).read())
print(open(os.path.join(TAB, "loop_stats.md")).read())
print(json.dumps(summary, indent=1, ensure_ascii=False))
