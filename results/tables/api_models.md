# API models

Accuracy by length (correct / 100, 1 trial, first integer after stripping commas)

| Model | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | Overall (Wilson 95% CI) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen4 35B-A3B | 100 | 17 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 118/1000 = 11.8% [9.9, 13.9] |
| DeepSeek V4.1 Flash | 100 | 90 | 27 | 10 | 6 | 0 | 0 | 0 | 0 | 0 | 233/1000 = 23.3% [20.8, 26.0] |
| Inkling 2 Mini | 66 | 15 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 84/1000 = 8.4% [6.8, 10.3] |

| Model | Provider(s) | reasoning_tokens == 0 | > 0 | missing | Integer-only replies | Violations | Replies with + = * / | Errors |
|---|---|---|---|---|---|---|---|---|
| Qwen4 35B-A3B | Darkbloom (1000) | 1000/1000 | 0 | 0 | 987/1000 | 13 | 13 | 0 |
| DeepSeek V4.1 Flash | Inferact vLLM (1000) | 1000/1000 | 0 | 0 | 1000/1000 | 0 | 0 | 0 |
| Inkling 2 Mini | NextBit (1000) | 1000/1000 | 0 | 0 | 302/1000 | 698 | 0 | 0 |

- Qwen4 35B-A3B non-integer replies: '7+3=' x2, '1+10' x1, '10+9' x1, '1+8+' x1, '10+1' x1, '1+1+' x1, '7+1+' x1, '1+4+' x1, '2+10' x1, '400+' x1, '1+2+' x1, '10+3' x1
- DeepSeek V4.1 Flash non-integer replies: none
- Inkling 2 Mini non-integer replies: '?' x646, '...' x34, 'We need' x8, '?\n\n' x5, '???' x4, 'Need compute' x1

## P(gold) by length

Missing from top-20: lower bound counts it as 0, upper bound as the smallest top-20 probability.

**Qwen4 35B-A3B**. Gold-token status: {'first_digit_in_top20': 995, 'first_digit_missing_from_top20': 5}. Sequence status: {'greedy_spelled_gold': 123, 'greedy_diverged': 877}

| Length | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| gold (first) token in top-20 (of 100) | 100 | 98 | 97 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| mean P(gold first token), lower bound | 1.000 | 0.265 | 0.109 | 0.100 | 0.161 | 0.106 | 0.128 | 0.124 | 0.090 | 0.061 |
| mean P(gold first token), upper bound | 1.000 | 0.265 | 0.109 | 0.100 | 0.161 | 0.106 | 0.128 | 0.124 | 0.090 | 0.061 |
| mean P(full gold digit sequence), greedy matched prefix else 0 | 1.000 | 0.165 | 0.011 | 0.000 | 0.003 | 0.000 | 0.000 | 0.002 | 0.000 | 0.000 |
| greedy output spelled gold (of 100) | 100 | 17 | 2 | 0 | 1 | 0 | 0 | 3 | 0 | 0 |
| mean P(generated first token) | 1.000 | 0.848 | 0.757 | 0.660 | 0.607 | 0.549 | 0.523 | 0.504 | 0.549 | 0.532 |
| accuracy (of 100) | 100 | 17 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

**DeepSeek V4.1 Flash**. Gold-token status: {'exact_token_in_top20': 496, 'missing_from_top20': 504}. Sequence status: n/a (whole-number tokens)

| Length | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| gold (first) token in top-20 (of 100) | 100 | 100 | 95 | 80 | 59 | 36 | 20 | 3 | 3 | 0 |
| mean P(gold first token), lower bound | 1.000 | 0.902 | 0.250 | 0.096 | 0.037 | 0.012 | 0.005 | 0.000 | 0.001 | 0.000 |
| mean P(gold first token), upper bound | 1.000 | 0.902 | 0.250 | 0.097 | 0.040 | 0.019 | 0.013 | 0.010 | 0.010 | 0.009 |
| mean P(generated first token) | 1.000 | 0.961 | 0.573 | 0.373 | 0.235 | 0.140 | 0.089 | 0.057 | 0.050 | 0.040 |
| accuracy (of 100) | 100 | 90 | 27 | 10 | 6 | 0 | 0 | 0 | 0 | 0 |

**Inkling 2 Mini**. Gold-token status: {'exact_token_in_top20': 173, 'missing_from_top20': 827}. Sequence status: n/a (whole-number tokens)

| Length | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| gold (first) token in top-20 (of 100) | 100 | 56 | 10 | 3 | 1 | 3 | 0 | 0 | 0 | 0 |
| mean P(gold first token), lower bound | 0.636 | 0.117 | 0.009 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| mean P(gold first token), upper bound | 0.636 | 0.120 | 0.016 | 0.006 | 0.004 | 0.004 | 0.004 | 0.004 | 0.005 | 0.005 |
| mean P(generated first token) | 0.807 | 0.379 | 0.149 | 0.101 | 0.098 | 0.108 | 0.110 | 0.107 | 0.092 | 0.115 |
| accuracy (of 100) | 66 | 15 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

