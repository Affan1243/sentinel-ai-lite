"""Bayesian risk estimate  P(compromised | evidence)  by sequential Bayes updates.

Hypothesis H = "device is compromised".  Start from a PRIOR, then for each piece of evidence e:

    P(H|e) = P(e|H) P(H) / ( P(e|H) P(H) + P(e|not H) (1 - P(H)) )

and the posterior becomes the prior for the next piece of evidence.

ASSUMPTIONS / LIMITATIONS
  * Evidence items are treated as conditionally independent given H (naive-Bayes style). In reality the
    ML score, rules and failed-login count are correlated (rules are partly derived from the same
    flows), so this OVERSTATES confidence a little.
  * Priors and likelihood tables are hand-chosen and SIMULATED, not estimated from real incidents.
  * Evidence is discretised into bins; the tables below give P(bin | H) and P(bin | not H).
"""

PRIOR = 0.02    # base rate: ~2% of devices are compromised at any time (assumed)

# evidence -> list of (bin name, P(bin | compromised), P(bin | not compromised)); each column sums to 1
LIKELIHOODS = {
    "ml_probability": [("high (>=0.8)", 0.80, 0.03), ("medium (0.5-0.8)", 0.15, 0.07), ("low (<0.5)", 0.05, 0.90)],
    "rules_fired": [("0 rules", 0.05, 0.80), ("1-2 rules", 0.30, 0.17), ("3+ rules", 0.65, 0.03)],
    "failed_logins": [("<5", 0.15, 0.90), ("5-19", 0.35, 0.09), ("20+", 0.50, 0.01)],
    "unusual_outbound": [("yes", 0.60, 0.02), ("no", 0.40, 0.98)],
}


def bayes_update(prior, p_e_h, p_e_not_h):
    num = p_e_h * prior
    return num / (num + p_e_not_h * (1 - prior))


def _bin(evidence, value):
    if evidence == "ml_probability":
        return 0 if value >= 0.8 else 1 if value >= 0.5 else 2
    if evidence == "rules_fired":
        return 0 if value == 0 else 1 if value <= 2 else 2
    if evidence == "failed_logins":
        return 0 if value < 5 else 1 if value < 20 else 2
    if evidence == "unusual_outbound":
        return 0 if value else 1
    raise ValueError(evidence)


def compute_risk(ml_prob, rules_fired, failed_logins, unusual_outbound, prior=PRIOR):
    """Return (final_risk, steps). `steps` lists every update so the dashboard can show it."""
    values = {"ml_probability": ml_prob, "rules_fired": rules_fired, "failed_logins": failed_logins,
              "unusual_outbound": bool(unusual_outbound)}
    p, steps = prior, []
    for ev, val in values.items():
        name, p_h, p_nh = LIKELIHOODS[ev][_bin(ev, val)]
        new = bayes_update(p, p_h, p_nh)
        steps.append(dict(evidence=ev, observed=val if ev != "ml_probability" else round(float(val), 3), bin=name,
                          p_e_given_compromised=p_h, p_e_given_not=p_nh, likelihood_ratio=round(p_h / p_nh, 2),
                          prior=round(p, 5), posterior=round(new, 5)))
        p = new
    return p, steps
