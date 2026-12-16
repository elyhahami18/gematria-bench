"""Canonical batch-size-1 evaluation of the variable-loop model thinkingmachines/TML-d24-varloop-research:
each question is evaluated alone (no batching, no teacher-forcing suffix). The greedy answer and
P(gold) both come from the SAME prompt-only forward (all golds are single tokens, asserted).

Usage (GPU, from the repo root):
    python scripts/run_looped_model.py --passes 1 2 3 4 5 6 7 8
    # empty-thinking-block header variant (run at 3 passes):
    python scripts/run_looped_model.py --passes 3 --empty-think --tag emptythink

Prompt: the benchmark prompt as one user message; chat template with reasoning_effort="none"
(the template adds a system message "Thinking effort level: 0"). Even at effort 0 the model opens a
<|content_thinking|> channel, so the assistant answer header is prefilled and max_new_tokens=4 of
answer content are decoded greedily, so no thinking tokens are possible.
    default header:     <|message_model|><|content_text|>
    --empty-think:      <|message_model|><|content_thinking|><|end_message|><|message_model|><|content_text|>

Loop count: config.json carries loop_config.num_passes=3, and the documented
from_pretrained(..., text_config={"loop_num_passes": N}) is silently overridden to 3. So the model is
loaded once and model.config.text_config.loop_num_passes is set at runtime (the decoder reads it on
every forward pass).
Weights: bf16 (transformers dequantizes the NVFP4/MXFP8 experts on load), use_kernels=False.

Writes results/raw/looped/<tag>_N<passes>.jsonl (default tag "single").
Environment used: transformers 5.27.1, torch 2.15, one NVIDIA H100.
"""
import argparse, json, math, os, re, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from gematria_bench.prompt import make_prompt

MODEL_ID = "thinkingmachines/TML-d24-varloop-research"
ANSWER_HEADER = "<|message_model|><|content_text|>"
EMPTY_THINK_HEADER = "<|message_model|><|content_thinking|><|end_message|><|message_model|><|content_text|>"


def main():
    import torch
    from transformers import AutoModelForMultimodalLM, AutoTokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument("--passes", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6, 7, 8])
    ap.add_argument("--header", default=None, help="override the prefilled assistant header")
    ap.add_argument("--empty-think", action="store_true", help="prefill an empty thinking block before the answer header")
    ap.add_argument("--tag", default="single")
    ap.add_argument("--questions", default=os.path.join(ROOT, "data", "questions.jsonl"))
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "results", "raw", "looped"))
    args = ap.parse_args()
    header = args.header or (EMPTY_THINK_HEADER if args.empty_think else ANSWER_HEADER)

    tok = AutoTokenizer.from_pretrained(MODEL_ID)

    def render(q):
        return tok.apply_chat_template([{"role": "user", "content": [{"type": "text", "text": make_prompt(q["letters"])}]}],
                                       reasoning_effort="none", tokenize=False, add_generation_prompt=True)

    def ids(s): return tok(s, add_special_tokens=False)["input_ids"]

    qs = [json.loads(l) for l in open(args.questions)]
    model = AutoModelForMultimodalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cuda", use_kernels=False).eval()
    dev = model.device
    os.makedirs(args.out_dir, exist_ok=True)
    print("header:", repr(header), "| rendered prompt + header:", repr(render(qs[0]) + header), flush=True)
    for N in args.passes:
        model.config.text_config.loop_num_passes = N
        assert model.config.text_config.loop_num_passes == N
        t0 = time.time(); recs = []
        with torch.no_grad():
            for q in qs:
                p = ids(render(q) + header); g = ids(str(q["answer"])); assert len(g) == 1, g
                x = torch.tensor([p], device=dev)
                out = model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=4, do_sample=False,
                                     output_logits=True, return_dict_in_generate=True)
                lp = torch.log_softmax(out.logits[0][0].float(), -1)
                gen = out.sequences[0][len(p):].tolist()
                raw = tok.decode(gen, skip_special_tokens=False); clean = tok.decode(gen, skip_special_tokens=True)
                seg = raw.split("<|end_message|>")[0]
                m = re.search(r"\d+", seg.replace(",", "")); pred = int(m.group()) if m else None
                top = torch.topk(lp, 5)
                recs.append({"id": q["id"], "length": q["length"], "letters": q["letters"], "gold": q["answer"], "N": N,
                             "gen_raw": raw, "gen": clean, "pred": pred, "correct": pred == q["answer"],
                             "only_int": bool(re.fullmatch(r"\s*\d+\s*", seg)), "gold_tokens": g,
                             "logp_gold": lp[g[0]].item(), "p_gold": math.exp(lp[g[0]].item()),
                             "gold_first_is_argmax": int(lp.argmax()) == g[0], "gold_rank": int((lp > lp[g[0]]).sum().item()) + 1,
                             "top5_first": [[tok.decode([t]), round(math.exp(v), 5)] for v, t in zip(top.values.tolist(), top.indices.tolist())]})
        with open(os.path.join(args.out_dir, "%s_N%d.jsonl" % (args.tag, N)), "w") as f:
            for r in recs: f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print("RESULT N=%d acc=%.3f mean_p_gold=%.3f time=%.0fs" % (N, sum(r["correct"] for r in recs) / len(recs),
              sum(r["p_gold"] for r in recs) / len(recs), time.time() - t0), flush=True)
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
