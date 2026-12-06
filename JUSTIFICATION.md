# JUSTIFICATION — Choosing and Defending an Ordering Route

## 1. Recommendation and Target Shop Manager

I recommend **Value Iteration** when the shop manager knows (or can reliably estimate) the daily demand distribution and cost parameters, and **Q-learning** as the operational fallback when no transition model is available and the shop must learn from live daily sales—specifically for a manager facing non-zero fixed delivery fees ($K > 0$) who wants to avoid the structural losses of a simple order-up-to rule.

In the synthetic Lecture 11.1 shop, **Value Iteration** is the clear first choice whenever a model exists: it computes the exact optimal policy in **0.01–0.02 seconds** with **0 days of real-world experience** (`8,460.2` tenge at $K = 0$; `6,065.5` tenge at $K = 200$). However, if the manager lacks the demand distribution `P` and reward matrix `R` (or if demand is non-stationary), **Q-learning** is the only model-free route capable of discovering two-threshold $(s, S)$ batching policies, outperforming the order-up-to sweep at every tested day budget from `1,000` to `100,000` days when $K = 200$.

## 2. Grounding in Computational Principles

The three routes differ fundamentally in what they assume and what function class they search over:

- **Order-Up-To Sweep (Simulation-Based Policy Search over a Restricted Class):** Evaluates 11 fixed-structure policies ("if stock $< S$, order up to $S$"). Because it only simulates episodes without a Bellman operator or state-action value table, it is restricted to a single threshold $S$ where reorder point $s = S - 1$. At $K = 0$, the true optimal policy happens to be an order-up-to rule (`order up to 4 when stock <= 3`), so the sweep achieves `0.0` regret. Once a fixed delivery fee $K > 0$ is introduced, the optimal policy becomes an **$(s, S)$ policy** with hysteresis ($s < S - 1$): wait until stock drops to $s$, then batch-order up to $S$ to amortize the delivery fee. Because an order-up-to rule cannot wait—it reorders even a single unit whenever stock drops by 1—it is structurally incapable of representing $(s, S)$ batching.
- **Value Iteration (Exact Dynamic Programming via Bellman Optimality):** Applies the Bellman optimality operator $V_{k+1}(s) = \max_{a \in \mathcal{A}(s)} \left[ R(s, a) + \gamma \sum_{s'} P(s' \mid s, a) V_k(s') \right]$ synchronously across all 11 states. Because $\gamma = 0.95 < 1$, the Bellman operator is a $\gamma$-contraction in the max-norm, guaranteeing convergence to the unique fixed point $V^*$ and an exact optimal deterministic policy $\pi^*$ with zero variance.
- **Q-Learning (Model-Free Off-Policy TD Control):** Approximates $Q^*(s, a)$ directly from sampled transitions $(s, a, r, s')$ via $Q(s, a) \leftarrow Q(s, a) + \alpha [r + \gamma \max_{a'} Q(s', a') - Q(s, a)]$, using $\varepsilon$-greedy exploration ($\varepsilon = 0.2$) and decaying step size $\alpha / (1 + n / 50)$. Because it optimizes per state-action pair without restricting the policy to a single threshold, it can learn $(s, S)$ batching policies from experience alone, though at the cost of sample variance across seeds and sensitivity to finite-sample exploration.

## 3. Choice of Fixed Delivery Fee ($K = 200$ tenge)

From the Part 4a sweep over $K \in \{0, 50, 100, 200, 300, 400\}$, I chose **`FIXED_COST = 200` tenge** per delivery. Economically, 200 tenge equals the exact gross margin of one sold unit (`price 500 - unit_cost 300 = 200` tenge), meaning a 1-unit top-up barely breaks even before holding costs. Empirically, $K = 50$ creates only a minor gap (`54.3` tenge regret for order-up-to), whereas at $K = 200$ the optimal policy shifts decisively to batching (`order up to 6 when stock <= 2`), the best order-up-to rule (`level 4`) suffers **`983.3` tenge regret** (losing ~16.2% of the `6,065.5` tenge optimum), and the optimal score remains comfortably positive without collapsing into extreme under-ordering.

## 4. Empirical Evidence

### Baseline Shop ($K = 0$, $\gamma = 0.95$, 10 seeds)
| Route | Mean Score (tenge) | SD | Min – Max | Mean Regret | Env Steps | Backups | Sec/Run |
|---|---|---|---|---|---|---|---|
| Value Iteration | `8,460.2` | `0.0` | `8,460.2 – 8,460.2` | `0.0` | `0` | `25,476` | `0.01` |
| Order-up-to Sweep | `8,460.2` | `0.0` | `8,460.2 – 8,460.2` | `0.0` | `33,000` | `0` | `0.58` |
| Q-learning (100k) | `8,421.0` | `41.5` | `8,341.5 – 8,460.2` | `39.2` | `100,000` | `100,000` | `4.56` |

At $K = 0$, both Value Iteration and the Sweep achieve `0.0` regret (both find `order up to 4 when stock <= 3`), while Q-learning trails slightly with `39.2` mean regret (`sd = 41.5`), though seed 0 reaches `8,460.2` (`0.0` regret).

### Perturbed Shop ($K = 200$ tenge delivery fee, 10 seeds)
| Route | Mean Score (tenge) | SD | Min – Max | Mean Regret | Env Steps | Backups | Sec/Run |
|---|---|---|---|---|---|---|---|
| Value Iteration | `6,065.5` | `0.0` | `6,065.5 – 6,065.5` | `0.0` | `0` | `24,882` | `0.02` |
| Order-up-to Sweep | `5,082.2` | `0.0` | `5,082.2 – 5,082.2` | `983.3` | `33,000` | `0` | `0.70` |
| Q-learning (100k) | `5,979.3` | `108.2` | `5,691.6 – 6,044.3` | `86.2` | `100,000` | `100,000` | `4.37` |

With $K = 200$, the order-up-to sweep gets stuck at `level 4` (`983.3` regret), while Q-learning cuts regret by **more than 11x** to `86.2` tenge on average (best seed `6,044.3`, only `21.2` below optimum), though with higher variance (`sd = 108.2`).

### Matched Day-Budget Comparison at $K = 200$ (Part 4c)
| Day Budget | Q-Learning Mean Regret (SD) | Q-Learning Max Regret | Sweep Days Used (Episodes) | Sweep Mean Regret | Sweep Max Regret |
|---|---|---|---|---|---|
| `1,000` | `641.8` (`355.3`) | `1,424.8` | `2,200` (`2`) | `1,004.2` | `1,192.5` |
| `3,000` | `351.4` (`221.3`) | `747.6` | `2,200` (`2`) | `1,004.2` | `1,192.5` |
| `10,000` | `204.6` (`203.2`) | `687.3` | `9,900` (`9`) | `1,004.2` | `1,192.5` |
| `30,000` | `46.2` (`40.5`) | `135.5` | `29,700` (`27`) | `983.3` | `983.3` |
| `100,000` | `86.2` (`108.2`) | `373.9` | `99,000` (`90`) | `983.3` | `983.3` |

Q-learning's mean regret is lower than the sweep's across **all five budgets** (`[1000, 3000, 10000, 30000, 100000]`). Notably, at `1,000` days Q-learning's *worst* seed (`1,424.8`) is worse than the sweep's worst (`1,192.5`), but by `3,000` days even Q-learning's worst seed (`747.6`) beats the sweep's mean (`1,004.2`).

## 5. Defence, Reversal Conditions, and Limits

**Why Value Iteration (with Q-learning as model-free fallback) beats the Order-Up-To Sweep:** Even though the sweep is conceptually simple, it fails structurally whenever fixed delivery costs exist, locking in a `983.3` tenge penalty at $K = 200$ regardless of how many episodes it simulates (`983.3` regret even at `99,000` days). Value Iteration eliminates this structural error and variance completely in `0.02` seconds when the model is known; Q-learning eliminates most of the structural error (`86.2` mean regret at 100k days, `46.2` at 30k days) without needing the model.

**Conditions that would reverse the choice:**
1. **Model misspecification or non-stationary demand:** If `p_next` is unknown, estimated from biased data, or drifts seasonally, Value Iteration optimizes the wrong MDP; Q-learning (with non-decaying or reset step sizes) or online re-estimation would become preferable.
2. **Zero fixed ordering cost ($K = 0$) with a simulator but no explicit $P$ matrix:** At $K = 0$, the optimal policy is an order-up-to rule, so the sweep achieves `0.0` regret with `0.0` variance in `33,000` simulated days—beating Q-learning's `39.2` mean regret and `41.5` SD.
3. **Extreme risk aversion under tiny live budgets ($\le 1,000$ days):** If a real shop cannot simulate and can only afford `1,000` live days, Q-learning's worst-case regret (`1,424.8` tenge) exceeds the sweep's (`1,192.5` tenge) due to exploration variance.
4. **Large state/action spaces:** Tabular Value Iteration and tabular Q-learning both scale poorly if capacity grows to thousands of SKUs, whereas a parameterized $(s, S)$ heuristic search scales independently of state count.

**What this comparison cannot settle:**
- **Real-world sample cost vs. simulation:** The notebook treats 100,000 days as 4.4 seconds of CPU time, whereas in a physical shop 100,000 days is ~274 years; additionally, Q-learning explores suboptimal orders *while running*, incurring real-time exploration losses that the post-training `score_policy` metric does not penalize.
- **Model-estimation error:** Value Iteration is tested with the exact `p_next` and `reward` tables. In practice, estimating `p_next` from a few hundred days of sales data introduces estimation error not measured here.
- **Hyperparameter sensitivity:** Q-learning was run with fixed $\varepsilon = 0.2$, $\alpha = 0.5$, and `half_life = 50`; notice that mean regret actually rose slightly from `46.2` at `30,000` days to `86.2` at `100,000` days, indicating sensitivity to learning-rate decay and exploration noise that a tuned schedule could improve.

## 6. AI-Use Declaration

For this assignment, I used **Gemini** as a coding and writing assistant during the lab workflow:
- **Problem Decomposition (`DECOMPOSITION.md`):** I used Gemini to structure the subproblem boundaries, input/output contracts, and data-flow diagram to align with the assignment template before writing code. I reviewed and verified every assumption, constraint, and the rejected alternative split.
- **Notebook Implementation (`bellman_backup`, `epsilon_greedy`, `q_update`):** I used Gemini to verify the vectorized NumPy matrix multiplication shape for `bellman_backup` (`(p_next @ v).T`) and the masked action selection/in-place TD update for Q-learning. All unit tests (`check_bellman_backup`, `check_q_learning`) and full notebook experiments were executed in my own Google Colab session.
- **Analysis and Write-Up (`JUSTIFICATION.md`):** I used Gemini to organize the empirical tables and draft the written justification. Every numerical value, policy description, regret figure, and seed statistic cited in this document was copied directly from my own notebook's outputs and saved in `results.json`. I can independently explain the Bellman optimality equation, contraction mapping, $\varepsilon$-greedy exploration, TD updates, and the structural difference between order-up-to and $(s, S)$ policies.
