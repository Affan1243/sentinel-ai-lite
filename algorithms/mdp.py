"""Markov Decision Process for incident response + hand-written VALUE ITERATION.

STATES  : Normal, Suspicious, High Risk, Compromised, Contained
ACTIONS : monitor, investigate, restrict, isolate, escalate
All numbers below are ASSUMED (simulation), documented so they can be defended in a viva.

TRANSITIONS P[a][s] = distribution over next state (order: N, S, H, C, Cont)
  monitor     cheap but threats can progress.
  investigate gathers evidence: clears false alarms, slows progress.
  restrict    limits spread (partial containment) at some business cost.
  isolate     contains with 90% success - but isolating a healthy device is a false positive.
  escalate    a human analyst takes over: slower, often contains, small cost.

REWARD  R(s,a) = - damage[s] - disruption[a] - false_positive[s][a] + bonus[s] * P(Contained | s,a)
  damage[s]     : harm per step while the threat is active (Compromised hurts most)
  disruption[a] : business disruption / analyst time of the action
  false_positive: extra penalty for disruptive actions on devices that are probably fine
  bonus[s]      : reward for successfully containing a real threat

DISCOUNT gamma = 0.9 (future matters, but containing NOW is better than later).
"""
import numpy as np
import pandas as pd

STATES = ["Normal", "Suspicious", "High Risk", "Compromised", "Contained"]
ACTIONS = ["monitor", "investigate", "restrict", "isolate", "escalate"]
GAMMA = 0.9

TRANSITIONS = {
    "monitor":     [[.90, .10, 0, 0, 0], [.15, .40, .30, .15, 0], [0, .05, .35, .60, 0], [0, 0, 0, 1, 0], [0, 0, 0, 0, 1]],
    "investigate": [[.95, .05, 0, 0, 0], [.60, .33, .07, 0, 0], [.05, .25, .50, .20, 0], [0, 0, .10, .85, .05], [0, 0, 0, 0, 1]],
    "restrict":    [[.90, .10, 0, 0, 0], [.40, .45, .10, 0, .05], [0, .20, .45, .20, .15], [0, 0, .10, .60, .30], [0, 0, 0, 0, 1]],
    "isolate":     [[.05, 0, 0, 0, .95], [0, .05, 0, 0, .95], [0, 0, .05, .05, .90], [0, 0, 0, .10, .90], [0, 0, 0, 0, 1]],
    "escalate":    [[.90, .10, 0, 0, 0], [.50, .30, .10, 0, .10], [0, .10, .30, .10, .50], [0, 0, .10, .30, .60], [0, 0, 0, 0, 1]],
}
DAMAGE = {"Normal": 0, "Suspicious": 3, "High Risk": 12, "Compromised": 30, "Contained": 0}
DISRUPTION = {"monitor": 0, "investigate": 1, "restrict": 4, "isolate": 10, "escalate": 3}
FALSE_POSITIVE = {  # extra cost of a disruptive action on a (probably) healthy device
    ("Normal", "isolate"): 30, ("Suspicious", "isolate"): 10, ("Normal", "restrict"): 6,
    ("Suspicious", "restrict"): 2, ("Normal", "escalate"): 2}
CONTAIN_BONUS = {"Normal": 0, "Suspicious": 2, "High Risk": 15, "Compromised": 20, "Contained": 0}


class DefenseMDP:
    def __init__(self, gamma=GAMMA):
        self.states, self.actions, self.gamma = STATES, ACTIONS, gamma
        self.P = np.array([TRANSITIONS[a] for a in ACTIONS])           # shape [A, S, S]
        assert np.allclose(self.P.sum(axis=2), 1.0), "each transition row must sum to 1"
        self.R = np.zeros((len(STATES), len(ACTIONS)))
        for i, s in enumerate(STATES):
            for j, a in enumerate(ACTIONS):
                self.R[i, j] = (-DAMAGE[s] - DISRUPTION[a] - FALSE_POSITIVE.get((s, a), 0)
                                + CONTAIN_BONUS[s] * self.P[j, i, STATES.index("Contained")])

    def reward_table(self):
        return pd.DataFrame(self.R, index=STATES, columns=ACTIONS).round(2)

    def transition_table(self, action):
        return pd.DataFrame(self.P[ACTIONS.index(action)], index=STATES, columns=STATES)


def value_iteration(mdp: DefenseMDP, eps=1e-8, max_iter=2000):
    """Bellman optimality backup until the largest change < eps:  V(s) = max_a [ R(s,a) + gamma * sum_s' P(s'|s,a) V(s') ]"""
    S, A = len(mdp.states), len(mdp.actions)
    V, deltas = np.zeros(S), []
    for it in range(1, max_iter + 1):
        Q = np.zeros((S, A))
        for a in range(A):
            for s in range(S):
                Q[s, a] = mdp.R[s, a] + mdp.gamma * sum(mdp.P[a, s, s2] * V[s2] for s2 in range(S))
        V_new = Q.max(axis=1)
        delta = float(np.abs(V_new - V).max())
        deltas.append(delta)
        V = V_new
        if delta < eps:
            break
    policy = {mdp.states[s]: mdp.actions[int(Q[s].argmax())] for s in range(S)}
    return dict(V=V, Q=Q, policy=policy, iterations=it, deltas=deltas, converged=deltas[-1] < eps)


def state_from_risk(risk: float, contained: bool = False) -> str:
    """Map the Bayesian belief P(compromised) to an MDP state (documented thresholds)."""
    if contained:
        return "Contained"
    return "Normal" if risk < 0.15 else "Suspicious" if risk < 0.50 else "High Risk" if risk < 0.90 else "Compromised"
