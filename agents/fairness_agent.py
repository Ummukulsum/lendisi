# ============================================================
# agents/fairness_agent.py
#
# PURPOSE
#   LangGraph agent node that monitors fairness metrics and
#   generates a natural-language alert when thresholds are breached.
#
# MAPS TO YOUR DOCUMENT
#   Objective 4  : Agentic AI — fairness monitoring agent
#   Section 1.5.1: "A fairness monitoring agent that evaluates
#                   fairness metric outputs during system operation"
#   Section 2.2.6: Multi-agent orchestration using LangGraph
#
# HOW IT WORKS IN THE GRAPH (agents/graph.py)
#   This node runs FIRST on every prediction.
#   It receives the agent state, checks fairness metrics,
#   writes alerts back to state, then passes control to the
#   recourse agent node.
#
# INPUT  (from AgentState)
#   fairness_metrics  : Dict from fairness_evaluator.check_session_fairness()
#   fairness_log      : List of prediction log entries
#
# OUTPUT (written back to AgentState)
#   fairness_alerts   : List of alert strings
#   fairness_summary  : Human-readable summary string
# ============================================================

from typing import Any


def fairness_monitor_node(state: dict) -> dict:
    """
    Fairness monitoring agent node.

    Evaluates the session fairness metrics and writes alerts
    to the shared agent state. This is the first node in the
    LangGraph execution graph.

    Parameters
    ----------
    state : AgentState dict (defined in agents/graph.py)

    Returns
    -------
    Updated state dict with fairness_alerts and fairness_summary added
    """
    metrics = state.get("fairness_metrics", {})
    log     = state.get("fairness_log", [])
    alerts  = []

    n = metrics.get("n_predictions", 0)

    # ── Check 1: Disparate Impact Ratio ───────────────────────
    dir_running = metrics.get("dir_running")
    if dir_running is not None:
        if dir_running < 0.80:
            alerts.append(
                f"DIR ALERT: Session Disparate Impact Ratio = {dir_running:.2f} "
                f"(below 0.80 threshold). Female applicants are being approved "
                f"at a disproportionately lower rate than male applicants."
            )

    # ── Check 2: Approval rate imbalance ──────────────────────
    # Sanity check even without formal DIR — useful if gender data is thin
    if len(log) >= 3:
        import pandas as pd
        df = pd.DataFrame(log)
        if {"gender", "prediction"}.issubset(df.columns) and df["gender"].nunique() > 1:
            approved = df["prediction"].eq("Approved")
            rates = approved.groupby(df["gender"]).mean()
            if "F" in rates.index and "M" in rates.index:
                gap = abs(rates["M"] - rates["F"])
                if gap > 0.25 and dir_running is None:
                    alerts.append(
                        f"APPROVAL GAP: Approval rate gap between genders "
                        f"= {gap:.0%} in this session ({n} predictions). "
                        f"Monitor for potential bias."
                    )

    # ── Build human-readable summary ──────────────────────────
    if not alerts:
        if n < 5:
            summary = (
                f"Fairness monitoring active. {n} prediction(s) logged. "
                f"Insufficient data for formal metrics — need at least 5 predictions."
            )
        else:
            summary = (
                f"No fairness violations detected in this session "
                f"({n} predictions logged)."
            )
    else:
        summary = (
            f"⚠️ Fairness issues detected in session ({n} predictions):\n"
            + "\n".join(f"• {a}" for a in alerts)
        )

    return {
        **state,
        "fairness_alerts" : alerts,
        "fairness_summary": summary,
    }
