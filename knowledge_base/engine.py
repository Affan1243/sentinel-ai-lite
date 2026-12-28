"""Hand-written forward-chaining inference engine.

Idea: keep a working memory of FACTS. Repeatedly look for rules whose IF-part is satisfied by
the current facts and which have not fired yet; fire them (add their conclusions as new facts).
Stop when a full pass fires nothing. New facts can enable more rules in the next pass.
"""
from dataclasses import dataclass, field
from datetime import datetime
from knowledge_base.rules import RULES


def priority_level(score: int) -> str:
    return "low" if score < 2 else "medium" if score < 4 else "high" if score < 7 else "critical"


@dataclass
class InferenceResult:
    facts: dict
    fired: list = field(default_factory=list)    # [{rule, why, priority, iteration, description}]
    priority_score: int = 0

    @property
    def level(self):
        return priority_level(self.priority_score)

    def explanation(self):
        if not self.fired:
            return "No rules fired."
        return "\n".join(f"[pass {x['iteration']}] {x['rule']} (+{x['priority']}): {x['why']}" for x in self.fired)


class RuleEngine:
    def __init__(self, rules=None):
        self.rules = rules or RULES
        self.history = []     # investigation history (in memory; the pipeline also persists it in SQLite)

    def infer(self, facts: dict, device: str = "?") -> InferenceResult:
        wm = dict(facts)                        # working memory
        res = InferenceResult(facts=wm)
        done, iteration, changed = set(), 0, True
        while changed:
            changed, iteration = False, iteration + 1
            for rule in self.rules:
                if rule.name in done or not rule.condition(wm):
                    continue
                done.add(rule.name)
                wm.update(rule.conclusions)
                res.priority_score += rule.priority
                res.fired.append(dict(rule=rule.name, description=rule.description, why=rule.explain(wm),
                                      priority=rule.priority, iteration=iteration))
                changed = True
        self.history.append(dict(time=datetime.now().isoformat(timespec="seconds"), device=device,
                                 rules=[x["rule"] for x in res.fired], score=res.priority_score, level=res.level))
        return res
