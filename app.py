"""
Hugging Face Spaces — Interactive Demo for Budget Optimizer OpenEnv
===================================================================
Launch: python app.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import gradio as gr
from env.budget_env import BudgetOptimizerEnv, BudgetAction
from agent.baseline import rule_based_policy, greedy_policy, random_policy

POLICIES = {
    "Rule-Based (50/30/20)": rule_based_policy,
    "Greedy Savings":        greedy_policy,
    "Random":                random_policy,
}


def run_demo(task_id: str, policy_name: str, seed: int):
    policy = POLICIES[policy_name]
    env    = BudgetOptimizerEnv(task_id=task_id, seed=seed)
    state  = env.reset(seed=seed)

    profile = state.profile
    income  = profile.monthly_income
    fixed   = sum(profile.fixed_expenses.values())
    debt    = sum(profile.debt_payments.values())
    avail   = income - fixed - debt

    history = []
    done    = False
    step    = 0

    while not done:
        action = policy(state)
        result = env.step(action)
        step  += 1
        alloc  = result.state.current_allocations
        history.append({
            "Step": step,
            "Reward": round(result.reward, 4),
            "Score":  round(result.state.score, 4),
            "Savings": f"${alloc.get('savings', 0):.0f}",
            "Food":    f"${alloc.get('food', 0):.0f}",
            "Remaining": f"${result.state.remaining_budget:.0f}",
        })
        state = result.state
        done  = result.done

    summary = (
        f"**Income:** ${income:.0f}/mo | "
        f"**Fixed:** ${fixed:.0f} | "
        f"**Debt (min):** ${debt:.0f} | "
        f"**Discretionary:** ${avail:.0f}\n\n"
        f"**Final Score:** {state.score:.4f} | "
        f"**Savings Rate:** {state.month_savings_rate * 100:.1f}%"
    )

    import pandas as pd
    df = pd.DataFrame(history)
    return summary, df


with gr.Blocks(title="Budget Optimizer OpenEnv") as demo:
    gr.Markdown("# 🏦 Budget Optimizer — OpenEnv Demo")
    gr.Markdown(
        "An AI agent allocates a household's monthly budget to maximize "
        "financial health. Choose a task difficulty and baseline policy."
    )

    with gr.Row():
        task_dd   = gr.Dropdown(["easy", "medium", "hard"], value="medium", label="Task Difficulty")
        policy_dd = gr.Dropdown(list(POLICIES), value="Rule-Based (50/30/20)", label="Policy")
        seed_sl   = gr.Slider(0, 100, value=42, step=1, label="Seed")

    run_btn = gr.Button("▶ Run Episode", variant="primary")

    summary_md = gr.Markdown()
    steps_tbl  = gr.DataFrame(label="Episode Steps")

    run_btn.click(run_demo, [task_dd, policy_dd, seed_sl], [summary_md, steps_tbl])

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
