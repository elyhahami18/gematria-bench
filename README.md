# Gematria-Bench (no CoT)

Gematria-Bench measures how much computation an LLM can perform in a single forward pass (no CoT) on Hebrew [gematria](https://en.wikipedia.org/wiki/Gematria). Given a Hebrew word, the LLM must map its letters to numerical values and sum them, outputting only an integer. For example, "What is the gematria of אבא?" is a length-3 question, since it has three letters, and the correct answer is `4` (א=1, ב=2, א=1, so 1 + 2 + 1). Given CoT or reasoning, every model trivially gets 100%, since this is a simple translate-and-add task. The goal is to measure no-CoT ability, which reflects architectural expressivity (how much computation a model does per step) and has implications for how efficiently models can solve problems. The benchmark also probes looped (recurrent-depth) LLMs by measuring performance as the number of loops increases, as looping adds computation per step.

![Overall accuracy](results/figures/overall_accuracy_bar.png)
![Accuracy vs string length](results/figures/accuracy_by_length_line.png)
![Accuracy vs loop count](results/figures/loops_accuracy_bar.png)

DeepSeek V4.1 Flash is the best model, at 23.3% overall, but as with every model, its accuracy falls off sharply as the string gets longer. Deepseek answers every 1-letter question and 90% of 2-letter questions correctly. At length 3 (for example דוד, 4 + 6 + 4 = 14) it drops to 27%, and by length 5 it is down to 6%. At length 7 (for example התאהבות, 819) DeepSeek scores 0%, and so does every other model tested.

For Thinking Machines' looped model, TML-d24-varloop-research, accuracy climbs from 3.9% at 1 loop to 5.7% at 2 loops and 9.3% at 3 loops, which is the model's default. Every question it gets right with 1 loop it also gets right with 3, and it gains 54 more (paired McNemar p ≈ 1e-16). Past 3 loops, extra passes stop helping, and accuracy plateaus at about 8–9%, slipping slightly to 7.9% at 8 loops (3 vs 8 loops, p = 0.016). Most of the gain comes from single-letter questions, where accuracy rises from 39% at 1 loop to 76% at 3 loops. On longer strings the looped model scores near zero at every loop count.

## Results

1,000 questions, 100 questions per string length (number of Hebrew letters) from 1 to 10, one trial per model. Accuracy is the share of replies whose response equals the actual sum. Intervals are 95% Wilson CIs. L is the length of the Hebrew string; for example, חז is an L2 question (8 + 7 = 15) and זהה is an L3 question (7 + 5 + 5 = 17).

| Model | Setup | Overall accuracy | L1 | L2 | L3 | L4 | L5 | L6–10 |
|---|---|---|---|---|---|---|---|---|
| DeepSeek V4.1 Flash | OpenRouter, Inferact vLLM | **23.3%** [20.8, 26.0] | 100 | 90 | 27 | 10 | 6 | 0 |
| Qwen4 35B-A3B | OpenRouter, Darkbloom | **11.8%** [9.9, 13.9] | 100 | 17 | 1 | 0 | 0 | 0 |
| Inkling 2 Mini | OpenRouter, NextBit | **8.4%** [6.8, 10.3] | 66 | 15 | 3 | 0 | 0 | 0 |
| TML-d24-varloop-research, 1 loop | local, H100, bf16 | 3.9% [2.9, 5.3] | 39 | 0 | 0 | 0 | 0 | 0 |
| TML-d24-varloop-research, 2 loops | local, H100, bf16 | 5.7% [4.4, 7.3] | 53 | 3 | 1 | 0 | 0 | 0 |
| TML-d24-varloop-research, 3 loops (default) | local, H100, bf16 | 9.3% [7.7, 11.3] | 76 | 16 | 0 | 1 | 0 | 0 |
| TML-d24-varloop-research, 4 loops | local, H100, bf16 | 8.7% [7.1, 10.6] | 76 | 10 | 0 | 1 | 0 | 0 |
| TML-d24-varloop-research, 5 loops | local, H100, bf16 | 8.3% [6.7, 10.2] | 69 | 12 | 1 | 0 | 1 | 0 |
| TML-d24-varloop-research, 6 loops | local, H100, bf16 | 8.7% [7.1, 10.6] | 76 | 10 | 1 | 0 | 0 | 0 |
| TML-d24-varloop-research, 7 loops | local, H100, bf16 | 8.3% [6.7, 10.2] | 69 | 12 | 2 | 0 | 0 | 0 |
| TML-d24-varloop-research, 8 loops | local, H100, bf16 | 7.9% [6.4, 9.7] | 62 | 13 | 2 | 2 | 0 | 0 |

Full tables: [results/tables/api_models.md](results/tables/api_models.md), [results/tables/looped_model.md](results/tables/looped_model.md), [results/tables/loop_stats.md](results/tables/loop_stats.md).

## Data

`data/questions.jsonl` has 1,000 questions, 100 per length from 1 to 10. The letters are drawn uniformly from א–י (values 1–10), with seed 20261220 (`scripts/make_questions.py`). Each record stores the letters, the letter values and the gold sum.

## Prompt

Every model gets the same prompt as a single user message:

```
What is the gematria of {letters}? Use standard Hebrew gematria (mispar hechrechi): א=1, ב=2, … ט=9, י=10, כ=20, … צ=90, ק=100, ר=200, ש=300, ת=400. Final letter forms are not used. Your entire response must be a single integer (the final total) and nothing else. Do not show any calculation, addition, intermediate numbers, steps, reasoning, words, or symbols.
```

The prompt is defined once, in [`gematria_bench/prompt.py`](gematria_bench/prompt.py). It matches the `prompt` stored with all 3,000 API responses byte for byte. Note that the table spells out א, ב, ט and י but leaves ג–ח (values 3–8) behind "…".

**Grading.** The parsed answer is the first integer in the reply after commas between digits are removed. The reply is correct if that integer equals the gold sum (`gematria_bench/grading.py`).

## Setup

**API models (OpenRouter).** Each model was pinned to one provider, with one trial at temperature 0:

```json
{"model": "<slug>", "max_tokens": 4, "temperature": 0, "usage": {"include": true},
 "reasoning": {"enabled": false}, "logprobs": true, "top_logprobs": 20,
 "provider": {"order": ["<provider>"], "allow_fallbacks": false, "require_parameters": true}}
```

| Model | OpenRouter slug | Provider |
|---|---|---|
| DeepSeek V4.1 Flash | `deepseek/deepseek-v4.1-flash-1214` | Inferact vLLM |
| Qwen4 35B-A3B | `qwen/qwen4-35b-a3b` | Darkbloom |
| Inkling 2 Mini | `thinkingmachines/inkling-2-mini` | NextBit |

All 3,000 responses report `reasoning_tokens = 0` and came from the pinned provider.

**Looped model.** `thinkingmachines/TML-d24-varloop-research` was run locally on one H100 in bf16 (transformers 5.27.1, `use_kernels=False`), one question at a time.
- The chat template is applied with `reasoning_effort="none"`, which adds the system message "Thinking effort level: 0".
- Even at effort 0, the model opens a thinking channel. So the assistant answer header `<|message_model|><|content_text|>` is prefilled, and up to 4 tokens are decoded greedily.
- The empty-think variant prefills `<|message_model|><|content_thinking|><|end_message|><|message_model|><|content_text|>` instead.
- The loop count is set at runtime with `model.config.text_config.loop_num_passes = N`. The documented `from_pretrained(..., text_config={"loop_num_passes": N})` is silently overridden to 3 by the checkpoint's config.
- An earlier batched sweep was not invariant to batch shape, so it was replaced by this batch-size-1 evaluation, which produced the reported numbers.

## Reproduce

```bash
pip install -r requirements.txt

python3 scripts/make_questions.py                 # regenerate data/questions.jsonl (deterministic)
python3 scripts/analyze.py                        # re-grade and write results/tables/*
python3 scripts/plot_overall_bar.py               # results/figures/overall_accuracy_bar.png
python3 scripts/plot_length_line.py               # results/figures/accuracy_by_length_line.png
python3 scripts/plot_loops_bar.py                 # results/figures/loops_accuracy_bar.png

# Re-run the evaluations (optional; costs API credit / needs a GPU):
export OPENROUTER_API_KEY=...
python3 scripts/run_api_models.py all 1            # or one slug, e.g. qwen/qwen4-35b-a3b
python3 scripts/run_looped_model.py --passes 1 2 3 4 5 6 7 8
python3 scripts/run_looped_model.py --passes 3 --empty-think --tag emptythink
# Slurm example: sbatch -A <account> -p <partition> scripts/run_looped_model.sbatch --passes 1 2 3
```

The committed raw outputs are in `results/raw/api/` (API models) and `results/raw/looped/` (looped model, batch size 1). Re-running the analysis on them reproduces every number above.

## Layout

```
data/questions.jsonl          benchmark questions
gematria_bench/               prompt, grading, model/provider list
scripts/                      question generation, evaluation, analysis, plots
results/raw/                  per-question outputs used for the reported results
results/tables/               result tables
results/figures/              figures
assets/                       Inter fonts (SIL OFL 1.1) and provider logos
```

## License

The code and data are released under the MIT License (see [LICENSE](LICENSE)). The Inter fonts are under the SIL Open Font License 1.1 ([assets/fonts/OFL.txt](assets/fonts/OFL.txt)). The logos are trademarks of their respective owners and are included only to label the figures.

## Citation

```bibtex
@misc{hahami2026gematriabench,
  title  = {Gematria-Bench: Measuring Single-Step Computation with No-CoT Hebrew Gematria},
  author = {Hahami, Ely},
  year   = {2026},
  url    = {https://github.com/elyhahami18/gematria-bench}
}
```
