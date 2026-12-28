"""Safety rule: never isolate a device on weak evidence.

Isolation is allowed ONLY if the Bayesian risk >= threshold OR a human analyst approved it.
A single ML prediction (however confident) is never enough: the risk already combines ML + rules +
logs, so requiring it means several independent signals must agree.
"""
from config import BAYES_ISOLATE_THRESHOLD


def apply_safety_rule(action, risk, analyst_approved=False, threshold=BAYES_ISOLATE_THRESHOLD):
    """Return (final_action, note). Downgrades 'isolate' to 'escalate' when evidence is insufficient."""
    if action == "isolate" and not analyst_approved and risk < threshold:
        return "escalate", (f"SAFETY RULE: isolate blocked - Bayesian risk {risk:.3f} < {threshold:.2f} "
                            "and no analyst approval; escalated to a human analyst instead.")
    if action == "isolate":
        why = "analyst approval" if analyst_approved else f"Bayesian risk {risk:.3f} >= {threshold:.2f}"
        return action, f"Safety rule satisfied ({why})."
    return action, ""
