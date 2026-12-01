
"""Apply the sealed heuristic market compatibility adapter to an isolated POV account."""
from pathlib import Path
import sys

OWNER = Path(__file__).resolve().parents[1]
ROOT = OWNER.parent.parent
ADAPTER = OWNER.parent/"external_baseline_sl_twap_adapter_v1"
for location in (ROOT, ADAPTER/"src"):
    if str(location) not in sys.path:
        sys.path.append(str(location))

from compatibility_adapter import CLOCK, HORIZON, LOTS, SCENARIOS, CompatibleMarket
from pov_agent import POVAgent


class POVMarket(CompatibleMarket):
    def __init__(self,lots,scenario,seed,total_percent):
        # The original constructor permits only its original agent keys.
        # Build the verified heuristic path, then replace its unattached
        # execution account before any reset, event, order or RNG draw.
        super().__init__(lots,scenario,seed,"sl_agent")
        actor = POVAgent(lots,total_percent,time_delta=CLOCK,terminal_time=HORIZON)
        self.agents = {actor.agent_id if key=="sl_agent" else key:
                       actor if key=="sl_agent" else component for key,component in self.agents.items()}
        self.execution_agent_id = actor.agent_id


def make_pov_market(lots,scenario,seed,total_percent):
    """Construct one unchanged market/clock with an isolated POV execution account."""
    return POVMarket(lots,scenario,seed,total_percent)
