# Real-paper eval (3 run(s) per paper)

| paper | labels | family ok | all checks ok | pass@k | pass^k | mean s | mean in tok | mean out tok |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| HML-example.pdf | A A A | 3/3 | 3/3 | True | True | 18.1 | 17556.3 | 5844.7 |
| Momentum-example.pdf | A A A | 3/3 | 3/3 | True | True | 27.5 | 23638.3 | 7955.7 |
| RMW-example.pdf | A A A | 3/3 | 3/3 | True | True | 53.0 | 50026 | 12035.3 |
| CMA-example.pdf | A A A | 3/3 | 3/3 | True | True | 40.0 | 16948.7 | 8146.7 |
| ST_Rev-example.pdf | C A A | 3/3 | 3/3 | True | True | 40.7 | 39383 | 7883 |
| LT_Rev-example.pdf | A A A | 3/3 | 3/3 | True | True | 63.2 | 21120.7 | 8721.7 |
| ff1993.pdf | A A A | 3/3 | 3/3 | True | True | 28.3 | 25183.7 | 9506.7 |
| jt1993.pdf | C C C | 3/3 | 3/3 | True | True | 55.2 | 36148.3 | 9512.7 |
| Accruals-example.pdf | B C C | 3/3 | 3/3 | True | True | 32.6 | 40235 | 7361.7 |
| Beta-example.pdf | C C C | 3/3 | 3/3 | True | True | 34.4 | 54604.7 | 7792 |
| Earnings-Price-example.pdf | B B B | 3/3 | 3/3 | True | True | 47.8 | 25291.7 | 7845.3 |
| Low-Volatility-example.pdf | C C C | 3/3 | 3/3 | True | True | 44.2 | 57577.3 | 8628.3 |
| Net-Share-Issues-example.pdf | D D D | 3/3 | 3/3 | True | True | 58.5 | 54642.3 | 10628 |

## Overall

- runs: 39 over 13 papers
- pass@3 (at least one run passes every gold check): 13/13
- pass^3 (every run passes): 13/13
- family correct: 39/39
- labels / statuses: {'A': 20, 'C': 12, 'B': 4, 'D': 3}
- mean seconds per run: 41.8 (max 139.8)
- mean model calls per run: 4.1
- mean tokens per run: in 35565.8, out 8604.7
- runs with retries: 1
- timeouts / errors: 0
- unverified quotes per run: 0.1
- reference max error (bps) where compared: 1.0
- mean cost per run: $0.0322 (max $0.0521)
