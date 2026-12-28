import numpy as np
from algorithms.csp import AllocationProblem, evaluate, greedy, solve_csp, MAX_SLOT
from algorithms.genetic_algorithm import genetic_algorithm


def random_problem(rng):
    n = int(rng.integers(3, 11))
    sev = rng.choice(["low", "medium", "high", "critical"], size=n)
    sk = rng.choice(["network", "identity", "forensics"], size=n)
    return AllocationProblem([dict(id=i + 1, severity=str(s), skill=str(k)) for i, (s, k) in enumerate(zip(sev, sk))])


def test_csp_never_double_books_and_respects_skills_and_deadlines():
    rng = np.random.default_rng(0)
    for _ in range(40):
        p = random_problem(rng)
        sol, _ = solve_csp(p)
        vals = [v for v in sol.values() if v is not None]
        assert len(vals) == len(set(vals)), "an analyst was double-booked"
        m = evaluate(p, sol)
        assert m["conflicts"] == 0
        for inc in p.incidents:
            if sol[inc["id"]]:
                assert sol[inc["id"]][1] <= MAX_SLOT[inc["severity"]]


def test_ga_never_worse_than_csp_seed():
    rng = np.random.default_rng(1)
    for _ in range(5):
        p = random_problem(rng)
        c, _ = solve_csp(p)
        ga, _ = genetic_algorithm(p, c, generations=30)
        assert evaluate(p, ga)["weighted_delay"] <= evaluate(p, c)["weighted_delay"]
        assert evaluate(p, ga)["conflicts"] == 0
        assert evaluate(p, greedy(p))["conflicts"] == 0
