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

    SP1 (ShopParams, GAMMA, score_policy)
      ├──► SP2a / SP2b / SP2c (produce candidate policies & resource counts)
      │         │
      │         ▼
      ├──► SP3 (Baseline comparison at K=0 across 10 seeds)
      │         │
      │         ▼
      └──► SP4 (Perturbed shop K>0 & matched day-budget runs)
                │
                ▼
           SP5 (results.json ──► JUSTIFICATION.md)

Each subproblem can be implemented independently from its input/output contract alone (e.g., `bellman_backup` only needs array shapes and the Bellman equation without knowing how `run_q_learning` works).

## 3. Constraints, assumptions and the reason for the split

- **Constraints:**
  - *Cross-route fairness (`SP3`, `SP4`):* All three routes must be evaluated on the exact same `ShopParams`, `GAMMA = 0.95`, `SEEDS = (0..9)`, and `score_policy` oracle.
  - *Algorithmic isolation (`SP2`):* `SP2a` may only simulate episodes; `SP2b` may read `p_next` and `reward` (0 environment steps); `SP2c` may only observe daily `(s, a, r, s')` transitions without reading `p_next`.
  - *Process (`SP1`–`SP5`):* `DECOMPOSITION.md` must be committed before code edits; all numbers in `JUSTIFICATION.md` must come from notebook outputs / `results.json`.
- **Assumptions:**
  - *Stationary MDP (`SP1`, `SP2b`, `SP2c`):* Daily demand probabilities and prices do not drift over time.
  - *Truncation, not termination (`SP2c`):* Resetting the 100-day episode in Q-learning is a calendar cutoff, so the final day still bootstraps $\gamma \max_{a'} Q(s', a')$.
  - *Zero lead time (`SP1`):* Orders placed at the start of a day arrive immediately before that day's demand.
  - *Exact oracle availability (`SP1`, `SP3`, `SP4`):* The true transition model is known to the evaluator so exact regret can be computed without simulation noise.
- **Rejected alternative split:** I considered splitting the project *by route end-to-end* (implementing and running all baseline, fixed-fee, and budget experiments for Sweep first, then all experiments for Value Iteration, then all for Q-learning, and combining tables at the end). I rejected this split because it duplicates the experimental harness (`K` sweeps, seed loops, budget loops) three times, increases the risk of mismatched parameters or seeds across routes, and hides side-by-side regret trade-offs until the very end.
- **Most damaging assumption if wrong:** *Stationary demand and known transition probabilities (`SP1` / `SP2b`).* If real shop demand shifted seasonally or `p_next` were misspecified, Value Iteration would compute an "optimal" policy for the wrong model with zero awareness of the mismatch, whereas model-free Q-learning could adapt from live experience.
