"""Genetic algorithm minimising severity-weighted response delay.

Chromosome : one gene per incident = index into that incident's legal domain (or -1 = unassigned).
Fitness    : weighted_delay + 10000 * conflicts  (lower is better).
Operators  : tournament SELECTION, uniform CROSSOVER, random-gene MUTATION, ELITISM (best survive).
Seeding    : the CSP solution (feasible) is put in the first population, so the GA can only improve on it.
"""
import numpy as np
from algorithms.csp import evaluate


def genetic_algorithm(problem, seed_solution=None, pop_size=60, generations=80, crossover_rate=0.85,
                      mutation_rate=0.15, elite=2, tournament=3, seed=42):
    rng = np.random.default_rng(seed)
    incs = problem.incidents
    domains = [problem.domain(i) for i in incs]
    n = len(incs)

    def decode(ch):
        return {incs[k]["id"]: (domains[k][g] if g >= 0 else None) for k, g in enumerate(ch)}

    def fitness(ch):
        m = evaluate(problem, decode(ch))
        return m["weighted_delay"] + 10000 * m["conflicts"]

    def random_gene(k):
        return int(rng.integers(-1, len(domains[k]))) if domains[k] else -1

    def encode(sol):
        ch = []
        for k, inc in enumerate(incs):
            v = sol.get(inc["id"])
            ch.append(domains[k].index(v) if v is not None and v in domains[k] else -1)
        return ch

    pop = []
    if seed_solution:
        base = encode(seed_solution)
        pop.append(base)
        for _ in range(pop_size // 3):                      # mutated copies of the seed
            c = list(base)
            if n:
                k = int(rng.integers(n))
                c[k] = random_gene(k)
            pop.append(c)
    while len(pop) < pop_size:
        pop.append([random_gene(k) for k in range(n)])

    history = []
    for _ in range(generations):
        scores = [fitness(c) for c in pop]
        order = np.argsort(scores)
        history.append(float(scores[order[0]]))
        nxt = [list(pop[i]) for i in order[:elite]]                      # elitism
        while len(nxt) < pop_size:
            def pick():
                cand = rng.integers(len(pop), size=tournament)
                return pop[int(min(cand, key=lambda i: scores[i]))]
            p1, p2 = pick(), pick()
            child = [a if rng.random() < .5 else b for a, b in zip(p1, p2)] if rng.random() < crossover_rate else list(p1)
            for k in range(n):
                if rng.random() < mutation_rate:
                    child[k] = random_gene(k)
            nxt.append(child)
        pop = nxt
    scores = [fitness(c) for c in pop]
    best = pop[int(np.argmin(scores))]
    return decode(best), history
