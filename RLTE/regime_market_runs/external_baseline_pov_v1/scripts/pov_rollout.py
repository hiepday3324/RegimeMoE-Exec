
"""Common native rollout and priced settlement checks for validation and calibration."""
from dataclasses import asdict
import math
import sys

from pov_integrity import OWNER, ROOT, SEALED
sys.path[0:0] = [str(OWNER/"src"),str(SEALED/"src"),str(ROOT)]

from pov_environment import HORIZON, CLOCK
from sl_twap_trace import check, fingerprint


def play(env):
    _,opening = env.reset()
    actor = env.agents[env.execution_agent_id]
    check(opening["time"]==0 and opening["volume"]==actor.initial_volume and not opening["terminated"],
          "Reset did not stop at the initial boundary before execution.")
    initial_direction = str(env.agents["strategic_agent"].direction)
    initial_bid = env.lob.get_best_price("bid")
    rewards = []
    for _ in range(HORIZON//CLOCK):
        _,reward,done,truncated,info = env.step()
        rewards.append(float(reward))
        check(not truncated,"Unexpected truncation in native execution.")
        if done:
            check(actor.volume==0 and actor.active_volume==0 and
                  actor.reference_bid_price==initial_bid and
                  math.isclose(math.fsum(rewards),info["reward"],rel_tol=0,abs_tol=1e-12),
                  "Native completion, reference or reward accounting failed.")
            return info,initial_direction
    raise RuntimeError("A native episode failed to complete on the registered execution clock.")


def pov_settlement(env,info,direction):
    actor = env.agents[env.execution_agent_id]
    ledger = actor.ledger
    trades = list(ledger.trades())
    parent = [t for t in trades if t.execution_participant]
    check(all(t.aggressor==actor.agent_id and t.resting_owner!=actor.agent_id and t.time>=0 for t in parent)
          and not env.lob.order_map_by_agent[actor.agent_id], "POV unexpectedly executed passive or warmup lots.")
    time = float(info["time"])
    terminal_lots = sum(t.lots for t in parent if t.time==HORIZON)
    regular_lots = sum(t.lots for t in parent if t.time<HORIZON)
    cash = math.fsum(t.price*t.lots for t in parent)
    ref = float(actor.reference_bid_price)
    cash_delta = cash-ref*actor.initial_volume
    external = ledger.external_lots
    check(0<time<=HORIZON and (terminal_lots>0)==(time==HORIZON) and
          terminal_lots+regular_lots==actor.initial_volume==actor.market_sells==ledger.execution_lots and
          regular_lots<=min(actor.initial_volume,math.floor(actor.rho*external)) and
          math.isclose(cash_delta/actor.initial_volume,info["reward"],rel_tol=0,abs_tol=1e-12),
          "Priced market matches do not reconcile with native settlement.")
    decisions = [asdict(d) for d in actor.decisions]
    check(decisions[0]["time"]==0 and decisions[0]["requested_lots"]==0 and
          decisions[-1]["time"]==time and all(a["target_lots"]<=b["target_lots"] for a,b in zip(decisions,decisions[1:])),
          "Opening, cumulative target or final POV decision timeline failed.")
    return dict(reward=float(info["reward"]), completion_time_s=time, natural_completion=time<HORIZON,
        parent_lots=actor.initial_volume, realized_regular_lots=regular_lots, terminal_liquidation_lots=terminal_lots,
        external_lots_before_settlement=external, regular_to_external=regular_lots/external if external else None,
        regular_share_total=regular_lots/(external+regular_lots) if external+regular_lots else None,
        matched_volume_legs=len(trades), warmup_trade_legs=sum(t.time<0 for t in trades),
        reference_bid=ref, proceeds_ticks=cash, cash_delta_ticks=cash_delta, initial_direction=direction,
        reversal_events=len(getattr(env.agents["strategic_agent"],"transitions",())),
        decisions=len(decisions), ordinary_requested_lots=sum(d["requested_lots"] for d in decisions if not d["terminal"]),
        ledger_sha256=fingerprint([[t.batch_index,t.message_index,t.leg_index,t.time,t.price,t.lots,
              t.aggressor,t.resting_owner,t.resting_order_id,t.execution_participant] for t in trades]),
        execution_decisions_sha256=fingerprint(decisions))
