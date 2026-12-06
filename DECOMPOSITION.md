# DECOMPOSITION — the task in named parts, before any code

## 1. The subproblems

The task is split into five named, non-overlapping subproblems:

1. **Shop & Scoring Definition (`SP1`)** — Defines the synthetic shop environment (`ShopParams`: capacity, prices, holding/shortage costs, demand distribution, optional fixed delivery fee $K$) and the exact infinite-horizon discounted evaluation oracle ($\gamma = 0.95$, start stock 5).
2. **Policy Construction (`SP2`)** — Produces an ordering policy $\pi(a \mid s)$ via three independent routes that share no internal state:
   - **Order-up-to sweep (`SP2a`):** Evaluates heuristic "top up to $S$" rules via simulated episodes.
   - **Value iteration (`SP2b`):** Computes the exact optimal policy from the full transition tensor $P$ and reward matrix $R$ via Bellman backups.
   - **Q-learning (`SP2c`):** Learns a state-action value table $Q(s, a)$ from sampled daily transitions using $\varepsilon$-greedy exploration and TD updates.
3. **Baseline Comparison (`SP3`)** — Runs all three routes on the lecture shop ($K = 0$) across the same ten random seeds (`0..9`), recording exact scores, regret, environment steps, backups, and wall-clock time.
4. **Condition & Budget Sensitivity (`SP4`)** — Introduces a non-zero fixed delivery fee ($K > 0$) to test how policies adapt, and compares the two sample-based routes (sweep vs. Q-learning) under matched day budgets (`1,000` to `100,000` days).
5. **Synthesis & Recommendation (`SP5`)** — Exports structured measurements to `results.json` and writes `JUSTIFICATION.md`, defending one route for a specific shop manager, stating reversal conditions, and identifying comparison limits.

**Completeness and non-overlap:** Together, `SP1`–`SP5` cover every requirement of the task (environment/scoring, three policy routes, baseline comparison, condition/budget change, and written justification). No two subproblems share a responsibility: `SP2` only produces policies, `SP3`–`SP4` only evaluate and compare them under controlled conditions, and `SP5` only interprets the outputs. A smaller split could merge `SP3` and `SP4` into a single "Evaluation" subproblem, but keeping them apart separates the fixed-condition benchmark ($K = 0$) from the parameter-perturbation and resource-budget experiments ($K > 0$, varying days).

## 2. Inputs, outputs and data flow

| Subproblem | Inputs (names, types, shapes) | Outputs (names, types, shapes) | Error / failure handling |
|---|---|---|---|
| **SP1: Shop & Scoring** | `ShopParams` (capacity `10`, prices, `demand_probs` tuple of len `7`, `order_fixed_cost: int`), `GAMMA: float = 0.95` | `p_next: float[11, 11, 11]`, `reward: float[11, 11]`, `mask: bool[11, 11]`, `score_policy` oracle (`float`) | Reject negative costs or non-normalized demand probabilities; `mask` blocks illegal orders exceeding capacity. |
| **SP2a: Sweep** | `ShopParams`, `GAMMA`, `episodes: int`, `seed: int` | `policy` (`probs: float[11, 11]`), `score: float`, `env_steps: int`, chosen level `S: int` | Enforce `episodes >= 2` so every level is sampled; illegal actions are never generated because order-up-to caps at capacity. |
| **SP2b: Value Iteration** | `p_next (11,11,11)`, `reward (11,11)`, `mask (11,11)`, `v (11,)`, `GAMMA` | `q: float[11, 11]`, optimal `policy`, `score: float`, `backups: int`, `env_steps: int (0)` | Ignore masked (`~mask`) entries during maximization; halt/flag if Bellman residual fails to converge within iteration limit. |
| **SP2c: Q-Learning** | `ShopParams`, `GAMMA`, `q_steps: int`, `seed: int`, `epsilon: float`, `alpha: float` | Learned `q: float[11, 11]`, greedy `policy`, `score: float`, `env_steps: int`, `backups: int` | Initialize illegal actions to `-inf` and restrict `epsilon_greedy` / `max` to `mask[s]` so illegal orders are never chosen or bootstrapped. |
| **SP3: Baseline** | `SHOP (K=0)`, `GAMMA`, `SEEDS: tuple[int, ...]`, `SP2` functions | `cmp_lecture` table (mean, sd, min, max score & regret per route) | Verify `check_bellman_backup` and `check_q_learning` unit tests pass before aggregating results. |
| **SP4: Sensitivity** | `SHOP_K (K>0)`, `GAMMA`, `SEEDS`, `BUDGETS: tuple[int, ...]` | `cmp_fee` table, `budget_rows: list[dict]` (regret across day budgets) | Require `FIXED_COST > 0`; report actual `sweep_days` when minimum `2` episodes exceed small budgets. |
| **SP5: Synthesis** | `cmp_lecture`, `cmp_fee`, `budget_rows` | `results.json`, `JUSTIFICATION.md` | Part 5 validation flags any failed check, `FIXED_COST <= 0`, or incomplete `BUDGETS`. |

**Data flow:**
