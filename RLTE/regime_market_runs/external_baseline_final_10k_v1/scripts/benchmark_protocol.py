
"""Prespecified cells and their two confirmatory comparison families."""
from benchmark_integrity import RUNS

LOTS = (20,60)
SCENARIOS = {"Stationary":(), "S1":(75,), "S4":(36,111), "S5":(36,75,114)}
EXTERNAL = ("SL","TWAP","Heuristic POV")
STATIONARY = ("G","F","A","Static-Old","Hybrid-Temporal")
DYNAMIC = ("G15","F15","A15","DualClock MoE","Oracle15")
CELLS = tuple((q,"Stationary") for q in LOTS) + tuple((q,s) for q in LOTS for s in SCENARIOS if s!="Stationary")
CLOCK, HORIZON = 15,150
MATCHED, WORKERS, RESAMPLES = 10000,8,20000
BOOT_SEEDS = {"Stationary":41204183,"Dynamic":304778619}
N_MAIN = len(CELLS)*len(EXTERNAL)*MATCHED
RATES = {20:(10,1,9),60:(30,3,7)}
CONTROL_OWNERS = {20:"strategic20_10k_reproduction_postmigration_v1",
                  60:"strategic60_10k_reproduction_postmigration_v1"}
DYNAMIC_OWNER = RUNS/"dynamic_dual_clock_final_10k_v1"
ORIGINAL_STATIONARY = (
    ("strategic20_five_policy_10k_v1",20,STATIONARY,50000),
    ("strategic60_hybrid_vs_static_10k_v1",60,("Static-Old","Hybrid-Temporal"),20000),
    ("strategic60_gfa_10k_v1",60,("G","F","A"),30000),
)
SL_RECEIPT = "04937bea7989ec676fa78854b1b951ed4cdf99ee5f6da2cdd43a0065fd5348f4"
POV_RECEIPT = "45c8fdd8461dfb7d503483294170693f2c0461c95df2c2091e89b5270e140d41"
FROZEN = {20:"cb77ac78efa351c01cc4cee98181cb46ac36f465f5c11e16295981e709f91626",
          60:"92ec19ff05d1ed6bc54e3ceb44168258572aae01f46b827a774230873996ff80"}
REWARD_UNIT = "native price ticks per initial parent-order lot"


def family(scenario):
    return "Stationary" if scenario=="Stationary" else "Dynamic"


def cohort(lot,scenario):
    return f"Stationary{lot}" if scenario=="Stationary" else "Dynamic"


def primary():
    return {group:[dict(inventory=q,scenario=s,candidate=method,comparator=p)
                   for q,s in CELLS if family(s)==group for p in EXTERNAL]
            for group,method in (("Stationary","Hybrid-Temporal"),("Dynamic","DualClock MoE"))}
