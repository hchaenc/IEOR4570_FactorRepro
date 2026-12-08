### User Story
As a financial professional reading asset-pricing papers, I want to know, given a paper's factor, whether it can be reproduced with public data, and whether its results are aligned with what the paper claims, so that we can validate the paper's reproducibility quickly via a safe test suite instead of manually spending weeks replicating it by hand. By using FactorRepro, I can confirm the potential usage of a new paper, whether it can generate additional returns, without worrying about pitfalls in common backtesting frameworks; the tool can automatically assign different levels of confidence to the results based on the facts.

### Design
Historical studies have found patterns in stock returns, such as smaller-size stocks tending to outperform larger-size stocks, or stocks that recently outperformed continuing to do so; these are called “factors” by researchers. A factor is a monthly simple return series built by portfolio sorts. By identifying patterns in new factors, we can quickly test the proposed factor’s performance by backtesting its results against historical data.

The requirements table extracted from each uploaded paper is compared field by field against each dataset domain, for example, sorting variables, number of groups, weighting methods, ranking window, holding period, market segment, and sample window. The comparison will return one of the four categories to ensure no false matches are claimed:
-	Exact: proceed to the next step
-	Approximation: a stated substitute exists
-	Needs info: the paper omits a required field
-	Not feasible: the existing data can not support it 

Only an exact match will continue to run by default, and the remaining match states will list every difference between the paper and the data and run only after the user approves a stated substitute; the four categories are then assigned labels A/B/C/D to show the confidence of the paper replication. 
-	A: successfully built, and matches the official series
-	B: rebuilt exactly as the paper describes, but lacks the official series to compare
-	C: the data can’t follow the paper exactly, and the user approved a stated substitute
-	D: the paper is missing information, or the data can’t support it.
Our framework only matches the official series (Ken French Data Library, which contains monthly calculated factor series with good maintenance) against the portfolio-level long-short series, so no PnL, risk, or transaction costs are involved.


### Evaluation

We evaluate the performance of FactorRepro based on the following aspects: whether it can verify factor construction methods described in papers, determine whether existing data supports reproduction, and validate the benefits of reproduction. We use 13 real papers to assess its end-to-end process and outputs, and use 4 synthetic cases to test the agent’s logic. The cases cover situations involving exact reproduction, missing information, approximate reproduction, and mismatch within the reference series.

Regarding how to measure the successful run evaluation, the conditions below must be followed: evidence from the original paper must be found for every key field the agent fills in, and quotes must be found on the right pages. When the agent makes a compatibility decision, it must match the gold label. Approximate plans must be approved by the user before execution if necessary. And the difference between the reproduced monthly returns and the official series must be smaller than 2 bp.

In our evaluation, all 13 papers were run 3 times. `pass^3` (all three runs passed) achieved a full mark of 13/13, and the factor type identification in all 39 runs was correct. There were no runtime errors or timeouts. In all papers that were identified as A label, the maximum error is around 1 basis point.

### Token Cost

We ran each sample at least 3 times and averaged the results. Our input is about 35566 tokens and the output is 8605 tokens. Every mission calls the agent about 4.1 times, including the Generator, Critic, and Revise. The token cost for the model “gemini-3.5-flash” is $1.50 per million inputs and $9.00 per million outputs. Thus, each mission costs about 0.057 to 0.215 dollars. Our average cost is $0.131, and the median is $0.139.

### Metrics

**Outcomes and User Behavior**. This aspect focuses on the question: do tasks finish, and do users trust the agents' output? So we need to consider the distribution of paper labels when making updates, as well as the failure and timeout rates. Another data point we have to watch is the approval and cancellation rates for approximate plans.

**Correctness**. We need to make sure the numbers and quotes are always right in the future. For example, the unverified quotes' rate and the probability of approximate plans running without approval

**Latency and Cost** need to be considered as the number of users scales up. Median and p95 time for first decision and full report show the latency, while tokens, model cost, and retry rate show the cost.

### Risk

The matcher’s ability to distinguish concepts with similar names but different definitions across papers without a quant expert verifying each paper's default context is one of the remaining risks. For example, the term “market” may refer to the US stock market in one paper and the Japanese stock market in another. Although we have now added an additional layer to check for definition discrepancies between the paper and the data, the boundary risk is that the current engine checks for 30 common constructed errors, but it may be difficult to detect a new error unique to the paper's background.