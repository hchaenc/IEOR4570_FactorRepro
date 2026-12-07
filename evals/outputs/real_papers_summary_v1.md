# Real-paper eval (3 run(s) per paper)

| paper | labels | family ok | all checks ok | pass@k | pass^k | mean s | mean in tok | mean out tok |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| HML-example.pdf | A A A | 3/3 | 3/3 | True | True | 34.1 | 26993 | 11011.7 |
| Momentum-example.pdf | A A A | 3/3 | 3/3 | True | True | 31.8 | 26498.3 | 9168.7 |
| RMW-example.pdf | A A A | 3/3 | 3/3 | True | True | 61.0 | 58085.7 | 12617.7 |
| CMA-example.pdf | A A A | 3/3 | 3/3 | True | True | 94.1 | 25430 | 11927.3 |
| ST_Rev-example.pdf | A A D | 3/3 | 2/3 | True | False | 72.6 | 35363.7 | 7966.3 |
| LT_Rev-example.pdf | A A A | 3/3 | 3/3 | True | True | 56.5 | 16349.3 | 5832 |
| ff1993.pdf | A A A | 3/3 | 3/3 | True | True | 58.9 | 22008.3 | 16233.7 |
| jt1993.pdf | error C C | 2/3 | 2/3 | True | False | 38.3 | 27058 | 6567.7 |
| Accruals-example.pdf | D D B | 3/3 | 3/3 | True | True | 41.0 | 39778 | 5955.3 |
| Beta-example.pdf | C C C | 3/3 | 3/3 | True | True | 46.2 | 49942.7 | 7383.7 |
| Earnings-Price-example.pdf | B C B | 3/3 | 3/3 | True | True | 55.2 | 30215.3 | 7588.7 |
| Low-Volatility-example.pdf | D D D | 3/3 | 3/3 | True | True | 81.8 | 69796.7 | 11064.3 |
| Net-Share-Issues-example.pdf | D D D | 3/3 | 3/3 | True | True | 47.4 | 45581.7 | 9335.3 |

## Overall

- runs: 39 over 13 papers
- pass@3 (at least one run passes every gold check): 13/13
- pass^3 (every run passes): 11/13
- family correct: 38/39
- labels / statuses: {'A': 20, 'D': 9, 'error': 1, 'C': 6, 'B': 3}
- mean seconds per run: 55.3 (max 164.9)
- mean model calls per run: 4.2
- mean tokens per run: in 36392.4, out 9434.8
- runs with retries: 0
- timeouts / errors: 1
- unverified quotes per run: 0.2
- reference max error (bps) where compared: 1.0
- mean cost per run: $0.0345 (max $0.0744)
