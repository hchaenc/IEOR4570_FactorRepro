# Real-paper eval (3 run(s) per paper)

| paper | labels | family ok | all checks ok | pass@k | pass^k | mean s | mean in tok | mean out tok |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ST_Rev-example.pdf | A A A | 3/3 | 3/3 | True | True | 34.3 | 31686.7 | 11586.3 |
| jt1993.pdf | C C C | 3/3 | 3/3 | True | True | 41.9 | 44982.3 | 11091 |
| Low-Volatility-example.pdf | C C C | 3/3 | 3/3 | True | True | 54.7 | 47115.7 | 5981 |

## Overall

- runs: 9 over 3 papers
- pass@3 (at least one run passes every gold check): 3/3
- pass^3 (every run passes): 3/3
- family correct: 9/9
- labels / statuses: {'A': 3, 'C': 6}
- mean seconds per run: 43.6 (max 76.1)
- mean model calls per run: 4.8
- mean tokens per run: in 41261.6, out 9552.8
- runs with retries: 0
- timeouts / errors: 0
- unverified quotes per run: 0.2
- reference max error (bps) where compared: 1.0
