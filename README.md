# 🏦 Budget Optimizer — OpenEnv Environment

> **OpenEnv Hackathon Submission** · Real-world Personal Finance RL Environment

A complete [OpenEnv](https://openenv.dev)-compatible environment where an AI agent learns to allocate a household's monthly budget across spending categories to maximize long-term financial health.

---

## 📋 Table of Contents
- [Overview](#overview)
- [Environment Description](#environment-description)
- [Action Space](#action-space)
- [Observation Space](#observation-space)
- [Reward Function](#reward-function)
- [Tasks](#tasks)
- [Setup & Installation](#setup--installation)
- [Quick Start](#quick-start)
- [Running Baselines](#running-baselines)
- [Running Tests](#running-tests)
- [Grading Your Agent](#grading-your-agent)
- [Deploy to Hugging Face Spaces](#deploy-to-hugging-face-spaces)
- [File Structure](#file-structure)

---

## Overview

**Budget Optimizer** simulates the real-world task of personal finance management. Each episode presents the agent with a unique household profile — income, fixed costs, debt obligations, and financial goals — and asks it to allocate the remaining discretionary budget across 7 spending categories.

The environment rewards:
- Staying within means (not overspending)
- Achieving a healthy savings rate (target ≥ 20%)
- Meeting essential needs (food minimum)
- Reducing debt beyond minimum payments
- Keeping lifestyle spending balanced

This is a **real-world task**, not a toy game. The scenarios are grounded in actual household financial patterns across income brackets.

---

## Environment Description

| Property | Value |
|---|---|
| **Env ID** | `BudgetOptimizer-v1` |
| **API** | `step()` / `reset()` / `state()` |
| **Action Space** | Continuous (7 float values, USD amounts) |
| **Observation Space** | Structured dict |
| **Reward Range** | `[0.0, 1.0]` |
| **Max Steps / Episode** | 5 |
| **Partial Reward Signals** | ✅ Yes |
| **Tasks** | 3 (easy → medium → hard) |

---

## Action Space

The agent outputs a `BudgetAction` with 7 fields, each a non-negative USD amount:

| Field | Description |
|---|---|
| `food` | Monthly food & groceries |
| `transport` | Transport costs (fuel, transit, etc.) |
| `entertainment` | Entertainment & leisure |
| `clothing` | Clothing & accessories |
| `personal_care` | Personal care & hygiene |
| `savings` | Savings contribution |
| `debt_extra` | Extra debt repayment beyond minimum |

**Constraint:** Total allocated ≤ discretionary budget (income − fixed expenses − minimum debt payments)

---

## Observation Space

The agent observes a `BudgetState` containing:

```python
BudgetState(
    profile=BudgetProfile(
        monthly_income=4200.0,
        fixed_expenses={"rent": 1050.0, "utilities": 120.0, "insurance": 150.0},
        debt_payments={"credit_card": 84.0, "student_loan": 84.0, "car_loan": 42.0},
        financial_goals={"emergency_fund_target": 12600.0, "retirement_contribution": 210.0},
        month=7
    ),
    current_allocations={"food": 0.0, ...},   # Current step's allocation
    remaining_budget=2670.0,                  # Unallocated discretionary budget
    month_savings_rate=0.0,                   # savings / income
    debt_to_income_ratio=0.05,                # total_debt_min / income
    steps_taken=0,
    done=False,
    score=0.0,                                # Best partial score so far
)
```

---

## Reward Function

Reward is computed as a sum of **5 partial signals**, each independently observable:

| Component | Max Weight | Condition |
|---|---|---|
| **Within means** | 0.30 | Total allocation ≤ discretionary budget |
| **Savings rate** | 0.30 | Savings ÷ income, target ≥ 20% |
| **Food minimum** | 0.15 | Food allocation ≥ $200 |
| **Extra debt repayment** | 0.15 | Paying above minimum on debt |
| **Entertainment cap** | 0.10 | Entertainment ≤ 15% of income |

**Total max reward per step: 1.0**  
The episode score is the **maximum reward achieved** across all steps.

---

## Tasks

### 🟢 Easy — Comfortable Household
- **Income:** $4,000–$5,000/month
- **Debt:** ~5% of income
- **Success threshold:** score ≥ 0.70
- **Focus:** Savings optimization with generous headroom

### 🟡 Medium — Average Working Family
- **Income:** $3,000–$4,000/month
- **Debt:** ~15% of income
- **Success threshold:** score ≥ 0.60
- **Focus:** Balance essentials, debt, and savings

### 🔴 Hard — Tight Budget Household
- **Income:** $2,500–$3,500/month
- **Rent:** 45% of income | **Debt:** ~25% of income
- **Success threshold:** score ≥ 0.45
- **Focus:** Survive, cover needs, find any savings possible

---

## Setup & Installation

### Option A — Local (no dependencies)
```bash
git clone https://huggingface.co/spaces/YOUR_USERNAME/budget-optimizer-openenv
cd budget-optimizer-openenv
python agent/baseline.py
```

### Option B — Docker
```bash
docker build -t budget-optimizer .
docker run budget-optimizer
```

### Option C — Hugging Face Spaces
The environment is deployed as a live Gradio demo — see [Deploy section](#deploy-to-hugging-face-spaces).

> **No pip dependencies required** for the core environment. Only `gradio` is needed for the interactive demo (`app.py`).

---

## Quick Start

```python
import sys
sys.path.insert(0, ".")

from env.budget_env import BudgetOptimizerEnv, BudgetAction

# Create environment
env = BudgetOptimizerEnv(task_id="medium", seed=42)

# Reset to start a new episode
state = env.reset()

print(f"Income: ${state.profile.monthly_income:.0f}/mo")
print(f"Fixed:  ${sum(state.profile.fixed_expenses.values()):.0f}/mo")
print(f"Debt:   ${sum(state.profile.debt_payments.values()):.0f}/mo")
print(f"Avail:  ${state.remaining_budget:.0f}/mo")

# Take a step with a manual allocation
action = BudgetAction(
    food=300,
    transport=150,
    entertainment=100,
    clothing=50,
    personal_care=50,
    savings=500,
    debt_extra=100,
)

result = env.step(action)
print(f"\nReward: {result.reward:.4f}")
print(f"Score:  {result.state.score:.4f}")
print(f"Info:   {result.info}")
```

---

## Running Baselines

```bash
python agent/baseline.py
```

This runs 3 baseline policies (random, rule-based, greedy) across all 3 tasks and prints a full grading report. Expected output:

```
🏦  BUDGET OPTIMIZER — BASELINE EVALUATION
    Episodes per task: 10  |  Seed: fixed per episode

  Task: EASY   [✅ PASS]  Mean: 0.7998  (threshold: 0.70)
  Task: MEDIUM [✅ PASS]  Mean: 0.7151  (threshold: 0.60)
  Task: HARD   [✅ PASS]  Mean: 0.5420  (threshold: 0.45)
  OVERALL MEAN SCORE: 0.6856
```

---

## Running Tests

```bash
python -m unittest discover tests/ -v
```

Expected: **13 tests, 0 failures**

---

## Grading Your Agent

```python
from graders.grader import grade, grade_all, print_grade_report

def my_policy(state):
    from env.budget_env import BudgetAction
    # ... your logic here ...
    return BudgetAction(food=300, transport=150, ...)

# Grade on a single task
result = grade(my_policy, task_id="hard", n_episodes=10)
print(result)

# Grade on all tasks
results = grade_all(my_policy, n_episodes=10)
print_grade_report(results)
```

Scores are in `[0.0, 1.0]`. A `GradeResult` contains:
- `mean_score`, `min_score`, `max_score`
- `success_rate` — fraction of episodes above threshold
- `passed` — True if `mean_score >= threshold`
- `episode_scores` — list of per-episode scores for reproducibility

---

## Deploy to Hugging Face Spaces

1. Create a new Space on [huggingface.co/spaces](https://huggingface.co/spaces) (SDK: Gradio)
2. Push this repository:
   ```bash
   git remote add hf https://huggingface.co/spaces/YOUR_USERNAME/budget-optimizer-openenv
   git push hf main
   ```
3. The Space will auto-build using the `Dockerfile` and launch `app.py`
4. The interactive Gradio demo will be live at your Space URL

Add `gradio` to `requirements.txt` before deploying the demo.

---

## File Structure

```
budget-optimizer-openenv/
├── env/
│   └── budget_env.py        # Core environment: BudgetOptimizerEnv, typed models
├── tasks/
│   └── tasks.py             # Task definitions (easy / medium / hard)
├── graders/
│   └── grader.py            # Grading functions: grade(), grade_all()
├── agent/
│   └── baseline.py          # 3 baseline policies + evaluation runner
├── tests/
│   └── test_env.py          # 13-test suite (unittest)
├── app.py                   # Gradio demo for Hugging Face Spaces
├── openenv.yaml             # Full OpenEnv spec
├── Dockerfile               # Container definition
├── requirements.txt         # Python dependencies
└── README.md                # This file
```

---

## License

MIT License — see [LICENSE](LICENSE) for details.
