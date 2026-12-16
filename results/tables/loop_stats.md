# Looped model: paired exact McNemar tests (batch size 1)

## Adjacent loop counts

| pair | acc A | acc B | A right/B wrong | A wrong/B right | p (all 1000) | p (length 1 only) | p (length>=2) |
|---|---|---|---|---|---|---|---|
| 1 vs 2 | 3.9% | 5.7% | 0 | 18 | 0.0000 | 0.0001 | 0.1250 |
| 2 vs 3 | 5.7% | 9.3% | 16 | 52 | 0.0000 | 0.0018 | 0.0023 |
| 3 vs 4 | 9.3% | 8.7% | 7 | 1 | 0.0703 | 1.0000 | 0.0703 |
| 4 vs 5 | 8.7% | 8.3% | 9 | 5 | 0.4240 | 0.0156 | 0.4531 |
| 5 vs 6 | 8.3% | 8.7% | 3 | 7 | 0.3438 | 0.0156 | 0.2500 |
| 6 vs 7 | 8.7% | 8.3% | 21 | 17 | 0.6271 | 0.3105 | 0.2500 |
| 7 vs 8 | 8.3% | 7.9% | 15 | 11 | 0.5572 | 0.1892 | 0.3750 |

Best loop count = 3. Other comparisons:

| pair | acc A | acc B | A right/B wrong | A wrong/B right | p |
|---|---|---|---|---|---|
| 1 vs 3 | 3.9% | 9.3% | 0 | 54 | 1.1e-16 |
| 1 vs 8 | 3.9% | 7.9% | 0 | 40 | 1.8e-12 |
| 3 vs 8 | 9.3% | 7.9% | 22 | 8 | 0.016 |
| 3 vs 5 | 9.3% | 8.3% | 15 | 5 | 0.041 |
| 2 vs 3 | 5.7% | 9.3% | 16 | 52 | 1.4e-05 |

## Header variant at 3 loops: answer header vs empty thinking block + answer header

| acc answer header | acc empty-think variant | only header correct | only variant correct | p |
|---|---|---|---|---|
| 9.3% | 11.3% | 10 | 30 | 0.0022 |
