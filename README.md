# Sentinel AI Lite — Explainable SOC Simulator

Replay a simulated corporate intrusion and follow the evidence from flagged traffic to analyst approval.

Sentinel is a local Python and Streamlit lab for exploring how a security operations center (SOC) detects, investigates, and responds to an incident. It generates traffic for a **30-device network**, compares three classifiers, and records the rules, risk estimates, and decisions behind each incident.

![Sentinel overview after the demo, showing 277 synthetic flows, 37 flagged flows, three incidents, and a threat chart](docs/screenshots/overview.png)

[Quick start](#quick-start) · [Dashboard tour](#dashboard-tour) · [How it works](#how-it-works) · [Experiment results](#experiment-results)

## Quick start

With Python 3.10 or newer, clone the repository and create a virtual environment.

```sh
git clone https://github.com/Affan1243/sentinel-ai-lite.git
cd sentinel-ai-lite
python -m venv .venv
```

Activate the virtual environment with `source .venv/bin/activate` on macOS or Linux, or `.\.venv\Scripts\Activate.ps1` in PowerShell.

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open [the local dashboard](http://localhost:8501). On first launch, Sentinel generates training data and caches the fitted models in `models/`. The app runs locally without API keys.

1. In **Overview + Live Monitor**, click **Run intrusion demo**. This resets the local simulation history and replays the scripted incident. **Start live monitor** generates a continuous stream of synthetic flows.
2. In **Detection + Investigation**, compare model metrics and confusion matrices, then trace a route from a suspicious workstation to a critical server.
3. In **Response Center**, select the incident for **WS-07**. Read **Risk & rules**, then open **Actions** to review the pending isolation or **Report** to download the incident write-up.

## Dashboard tour

### Detection and investigation

Compare breadth-first search, depth-first search, uniform-cost search, and A* on the same topology. The investigation view shows each path's cost, hop count, and explored nodes. The selected route is highlighted in amber.

![Investigation view with path costs and explored-node counts for four algorithms above a highlighted A* route](docs/screenshots/investigation.png)

### Response center

Inspect each Bayesian update, the rules that fired, and the policy's recommendation. Manual mode queues disruptive actions for approval. The **Analysts**, **Actions**, **Timeline**, and **Report** tabs show what happened next.

![Response Center showing the critical WS-07 incident, Bayesian evidence updates, and the rules that fired](docs/screenshots/response-center.png)

## How it works

| Stage | What Sentinel does |
| --- | --- |
| Generate and score flows | Produce synthetic traffic and compare a Decision Tree, Random Forest, and MLP on a held-out split. Flagged traffic can include modeled brute-force activity, port scans, or exfiltration. |
| Corroborate and investigate | Apply eight forward-chaining rules with explanations. Keep low-priority devices on the watchlist and compare graph searches for incidents. |
| Estimate risk and choose a response | Update the estimated compromise probability with four pieces of evidence. Solve a five-state Markov decision process (MDP) by value iteration and require risk of at least 0.90 or analyst approval for isolation. |
| Assign and document | Compare greedy scheduling, a constraint satisfaction solver, and a genetic algorithm. Store events, incidents, and reversible simulated actions in SQLite and build reports from those records. |

The search, inference, Bayesian updates, value iteration, and scheduling algorithms are implemented in the project. The classifiers use scikit-learn.

| Code | Responsibility |
| --- | --- |
| [`app.py`](app.py) and [`dashboard/`](dashboard/) | Streamlit entry point and the three dashboard views |
| [`simulation/`](simulation/) and [`ml/`](ml/) | Network topology, traffic generation, feature engineering, and training |
| [`pipeline.py`](pipeline.py) | Orchestration and logging for the full incident workflow |
| [`knowledge_base/`](knowledge_base/), [`algorithms/`](algorithms/), and [`investigation/`](investigation/) | Rule inference, decision algorithms, analyst scheduling, and the topology view |
| [`response/`](response/) and [`database/`](database/) | Approval and restoration, policy comparison, reports, and persistence |
| [`experiments/`](experiments/) and [`tests/`](tests/) | Seeded evaluation and automated tests |

## Experiment results

These figures describe the bundled **synthetic** benchmarks. The traffic generator makes classes easier to separate than real network traffic. The risk likelihoods and response costs are hand-set, and the Bayesian updates assume independent evidence.

| Benchmark | Result |
| --- | --- |
| Classifiers · 5 seeds | Random Forest had the highest mean macro F1 at **0.9933**, followed by Decision Tree at 0.9858 and MLP at 0.9801. |
| Graph search · 36 device pairs | A* explored **4.4** nodes on average versus **18.9** for uniform-cost search, with the same mean path cost. A*'s heuristic overhead slightly increased wall-clock time on this graph. |
| Analyst scheduling · 40 incident sets | Mean severity-weighted delay was **434.38** with the genetic algorithm, **450.58** with the constraint solver, and **485.10** with greedy scheduling. |
| Response policy · 50 alerts | MDP reduced false isolations from **6 to 0**, contained **22 of 23** malicious incidents versus **21 of 23** for the fixed rule, and lowered simulated cost from **770 to 494**. |

See the [full experiment report](results/RESULTS.md) and [CSV tables and charts](results/).

```sh
python -m pytest -q
python -m experiments.run_experiments
```

The experiment command regenerates the tables and charts in `results/`. Traffic and incidents are generated records, and response actions change only the local simulation state.
