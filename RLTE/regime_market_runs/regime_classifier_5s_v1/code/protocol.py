"""Preregistered protocol for the isolated five-second classifier experiment."""
from pathlib import Path

OWNER = Path(__file__).resolve().parents[1]
ROOT = OWNER.parents[1]
REPO = ROOT.parent
RUNS = OWNER.parent
SCHEMA = "independent_regime_classifier_5s_v1"
HORIZON = 150
INTERVAL = 5
WARMUP = 15
STRATEGIC_INTERVAL = 3
LOTS = {20: 67, 60: 147}
SOURCES = ("G", "F", "A")
PARTITIONS = ("TRAIN", "DEVELOPMENT", "TEST")
SIZES = {"TRAIN": 336, "DEVELOPMENT": 112, "TEST": 224, "SMOKE": 8}
STARTS = {
    20: {"TRAIN": 3946700000, "DEVELOPMENT": 3946710000, "TEST": 3946720000, "SMOKE": 3946730000},
    60: {"TRAIN": 3946740000, "DEVELOPMENT": 3946750000, "TEST": 3946760000, "SMOKE": 3946770000},
}

FIXED_TIMES = {
    1: ((15,), (27,), (45,), (60,)),
    2: ((15, 45), (24, 54), (30, 75), (45, 96)),
    3: ((15, 36, 66), (24, 51, 78), (30, 60, 90), (39, 69, 105)),
}
SCENARIOS = ("stationary", "fixed1", "fixed2", "fixed3", "random1", "random2", "random3")
MIN_DWELL = 15
STATIC_FEATURES = ("total_mof_5s", "short_mid_drift_5s", "cumulative_mid_change")
TEMPORAL_FEATURES = ("total_mof_5s", "short_mid_drift_5s", "obi_5_levels", "cumulative_mid_change",
                     "rolling_mof_mean", "rolling_mof_population_sd", "rolling_drift_population_sd")
WINDOWS = (3, 7)
C_GRID = (0.1, 1.0, 10.0)
FIT_RANDOM_STATE = 20261121
BOOTSTRAP_SEED = 56117817
BOOTSTRAP_REPLICATES = 2000
THRESHOLDS = {"A_probability_buy_lte": 0.20, "F_probability_buy_gte": 0.60, "otherwise": "G"}
CONFIRMATIONS = 2
FLOOR = 1e-6
WORKERS = 8
DECISIONS = HORIZON // INTERVAL


def blocks():
    return {f"{lots}/{split}": {"start": start, "capacity": SIZES[split]}
            for lots, starts in STARTS.items() for split, start in starts.items()}


def split_seeds(lots, split):
    start = STARTS[lots][split]
    return range(start, start + SIZES[split])
