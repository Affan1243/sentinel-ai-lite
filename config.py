"""Central configuration for SENTINEL AI Lite (all values are SIMULATION settings)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DB_PATH = ROOT / "data" / "sentinel.db"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

SEED = 42
LABELS = ["normal", "brute_force", "port_scan", "exfiltration"]
DEFAULT_MODEL = "random_forest"
ATTACK_THRESHOLD = 0.5            # attack_prob >= this => flow is "flagged"
EXTERNAL_BYTES_ALERT = 50_000_000  # 50 MB sent to outside = "unusual outbound transfer"
BAYES_ISOLATE_THRESHOLD = 0.90     # safety rule: isolate needs risk >= this (or analyst approval)
