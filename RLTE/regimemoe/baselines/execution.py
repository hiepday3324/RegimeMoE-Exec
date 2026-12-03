"""Construct and record the sealed baseline strategies on the native market."""

from contextlib import closing
from dataclasses import asdict, dataclass
import math

from regimemoe.baselines.market import CLOCK, HORIZON, LOTS, SCENARIOS, make_market
from regimemoe.baselines.pov import child_quantities, external_coefficient, make_frozen_pov_market
from regimemoe.common.frozen_models import MODELS_ROOT


POV = "Heuristic POV"
POLICIES = ("SL", "TWAP", POV)
LAST_OBSERVATION = HORIZON - CLOCK


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def integer(value):
    n = int(value)
    require(value == n, f"Native execution quantity or tick is not integral: {value}")
    return n


@dataclass(frozen=True, slots=True)
class EpisodeSpec:
    inventory: int
    scenario: str
    policy: str
    seed: int

    def __post_init__(self):
        if type(self.inventory) is not int or self.inventory not in LOTS or self.scenario not in SCENARIOS:
            raise ValueError("Expected Strategic20 or Strategic60 with Stationary, S1, S4 or S5.")
        if self.policy not in POLICIES:
            raise ValueError("Expected SL, TWAP or Heuristic POV.")
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("Expected a uint32 seed.")


def build_market(job, *, models_root=MODELS_ROOT):
    """Initialize the native agents without resetting or executing any events."""
    args = (job.inventory, job.scenario, job.seed)
    if job.policy == POV:
        return make_frozen_pov_market(*args, models_root=models_root)
    return make_market(job.policy, *args)


def summarize_execution(job, reference_bid, initial_regime, trace, *, pov_rate=None):
    """Reconstruct execution metrics from a recorded native episode."""
    parent = job.inventory
    boundaries = trace["boundaries"]
    finish, remaining, outstanding, reward, terminated = boundaries[-1]
    require(len(boundaries) >= 2 and boundaries[0] == [0, parent, 0, 0, False]
            and 0 < finish <= HORIZON and remaining == outstanding == 0 and terminated
            and all(0 <= row[2] <= row[1] <= parent and not row[4] for row in boundaries[:-1])
            and [row[0] for row in boundaries[:-1]] == list(range(0, CLOCK * (len(boundaries) - 1), CLOCK))
            and all(b[0] <= c[0] and b[1] >= c[1] for b, c in zip(boundaries, boundaries[1:])),
            "Native observation clock or inventory boundaries differ.")

    fills = trace["fills"]
    require(len({tuple(f[:3]) for f in fills}) == len(fills)
            and all(0 <= f[3] <= finish and type(f[4]) is int and type(f[5]) is int and f[5] > 0
                    and f[7] == (not f[6] and f[3] == HORIZON) for f in fills),
            "Expected unique, timed native priced legs.")
    executed = sum(fill[5] for fill in fills)
    cash = sum(fill[4] * fill[5] for fill in fills)
    passive = sum(fill[5] for fill in fills if fill[6])
    terminal = sum(fill[5] for fill in fills if fill[7])
    ticks = cash - parent * reference_bid
    require(executed == parent and (terminal > 0) == (finish == HORIZON)
            and abs(ticks / parent - reward) < 1e-12,
            "Priced native episode reward, quantity or liquidation does not reconcile.")

    calls = trace["calls"]
    expected = [0] if job.policy == "SL" else list(range(0, min(int(finish), LAST_OBSERVATION) + 1, CLOCK))
    require([c[0] for c in calls] == expected + ([HORIZON] if terminal else []),
            "Native execution-call clock changed.")
    if terminal:
        requests = calls[-1][-1]
        require(calls[-1][3] == terminal and bool(requests)
                and all(r[0] == "cancellation" for r in requests[:-1])
                and len({r[4] for r in requests[:-1]}) == len(requests) - 1
                and requests[-1] == ["market", "bid", None, terminal, None],
                "Native residual liquidation differs.")
    require(calls[0][1] == reference_bid, "The initial order call did not use the warmed reference bid.")

    turns = trace["realized_reversals"]
    schedule = SCENARIOS[job.scenario]
    observed = tuple(turn["effective_strategic_event_time"] for turn in turns)
    require(trace["scheduled_turns"] == list(schedule) and observed == schedule[:len(observed)]
            and all(time <= finish for time in observed) and all(time >= finish for time in schedule[len(observed):]),
            "Unexpected realized native reversal schedule.")
    direction = initial_regime
    require(direction in ("BUY", "SELL"), "Unexpected Strategic reset direction.")
    for turn in turns:
        after = turn["direction_after"].upper()
        require(turn["direction_before"].upper() == direction and after in ("BUY", "SELL") and after != direction
                and turn["requested_switch_time"] == turn["effective_strategic_event_time"],
                "Unexpected native reversal state.")
        direction = after

    pov = trace["pov_decisions"]
    regular = parent - terminal
    numerator = denominator = external = share = ratio = None
    if job.policy == POV:
        coefficient = external_coefficient(pov_rate)
        numerator, denominator = coefficient.numerator, coefficient.denominator
        require(len(pov) == len(calls) and pov[0][2:7] == [0, 0, 0, 0, 0],
                "The POV reset must exclude warmup trades and submit no order.")
        filled = external = observed_batches = 0
        by_time = {}
        for fill in fills:
            by_time[fill[3]] = by_time.get(fill[3], 0) + fill[5]
        for decision, call in zip(pov, calls, strict=True):
            time, batches, ext, previous, target, requested, actual, force = decision
            want_target, want_quantity = child_quantities(parent, coefficient, ext, filled)
            if force:
                want_quantity = parent - filled
            orders = [["market", "bid", None, requested, None]] if requested else []
            require(call[0] == time and call[3:5] == [parent - filled, 0] and call[-1] == orders
                    and force == (time == HORIZON) and observed_batches <= batches <= trace["native_batches"]
                    and external <= ext and previous == filled and target == want_target
                    and requested == want_quantity and 0 <= actual <= requested and actual == by_time.get(time, 0),
                    "A native POV decision disagrees with its causal participation rule.")
            filled += actual
            external, observed_batches = ext, batches
        require(filled == parent and passive == 0 and regular * denominator <= external * numerator,
                "POV realized participation or settlement differs.")
        share = regular / (external + regular) if external + regular else None
        ratio = regular / external if external else None
    else:
        require(pov is None and pov_rate is None, "Unexpected participation fields for SL or TWAP.")
        size = parent if job.policy == "SL" else parent // (HORIZON // CLOCK)
        for time, bid, ask, _, _, orders in calls[:len(expected)]:
            price = ask if time == 0 else bid + 1
            require(orders == [["limit", "ask", integer(price), size, None]], "Native SL/TWAP placement changed.")

    submissions = [(call[0], order) for call in calls for order in call[-1]]
    return dict(
        inventory=parent, scenario=job.scenario, policy=job.policy, seed=job.seed, initial_regime=initial_regime,
        native_reward=reward, reward_ticks=ticks, completion_s=finish, natural_completion=finish < HORIZON,
        regular_lots=regular, passive_lots=passive, aggressive_lots=parent - passive,
        regular_aggressive_lots=regular - passive, terminal_liquidation_lots=terminal,
        submitted_limit_lots=sum(o[3] for _, o in submissions if o[0] == "limit"),
        submitted_regular_market_lots=sum(o[3] for t, o in submissions if o[0] == "market" and t < HORIZON),
        submitted_terminal_market_lots=sum(o[3] for t, o in submissions if o[0] == "market" and t == HORIZON),
        executed_lots=executed, reference_bid=reference_bid, execution_proceeds_ticks=cash,
        scheduled_turns=len(schedule), realized_turns=len(turns), native_execution_calls=len(calls),
        remaining_inventory=remaining, pov_total_percent=pov_rate, pov_external_numerator=numerator,
        pov_external_denominator=denominator, external_realized_lots=external,
        realized_regular_share_total=share, realized_regular_to_external=ratio,
    )


class ExecutionRecord:
    def __init__(self, job):
        self.job = job
        self.calls, self.fills, self.boundaries = [], [], []
        self.batches = 0
        self.quantity = 0
        self.passive = 0

    def attach(self, actor):
        """Instrument this account while delegating every order and settlement."""
        original_generate = actor.generate_order
        original_update = actor.update_position_from_message_list
        owner = actor.agent_id

        def orders(lob, time):
            bid, ask = float(lob.get_best_price("bid")), float(lob.get_best_price("ask"))
            before, active = integer(actor.volume), integer(actor.active_volume)
            submitted = original_generate(lob=lob, time=time)
            requests = []
            for order in submitted or ():
                require(order.agent_id == owner and order.time == time, "Native execution request identity changed.")
                kind = order.type
                quantity = integer(order.volume) if kind in ("limit", "market") else None
                price = integer(order.price) if kind == "limit" else None
                side = getattr(order, "side", None)
                order_id = order.order_id if kind == "cancellation" else None
                require((kind == "limit" and side == "ask" and quantity > 0)
                        or (kind == "market" and side == "bid" and quantity > 0)
                        or (kind == "cancellation" and time == HORIZON),
                        "Unexpected native heuristic order.")
                requests.append([kind, side, price, quantity, int(order_id) if order_id is not None else None])
            self.calls.append([int(time), bid, ask, before, active, requests])
            return submitted

        def settlements(messages):
            batch = self.batches
            self.batches += 1
            before = actor.volume
            q = cash = passive = 0
            for index, msg in enumerate(messages):
                if msg.type != "market":
                    continue
                aggressive = msg.order.agent_id == owner
                if aggressive:
                    require(owner not in msg.passive_fills and msg.order.side == "bid",
                            "Native execution self-trade or wrong side.")
                    legs = (leg for group in msg.passive_fills.values() for leg in group)
                elif owner in msg.passive_fills:
                    require(msg.order.side == "ask", "A native passive execution matched the wrong side.")
                    legs = iter(msg.passive_fills[owner])
                else:
                    continue
                executed = proceeds = 0
                time = float(msg.order.time)
                terminal = aggressive and time == HORIZON
                for j, leg in enumerate(legs):
                    lot, price = integer(leg.filled_volume), integer(leg.order.price)
                    require(lot > 0 and 0 <= time <= HORIZON, "Invalid native execution fill leg.")
                    self.fills.append([batch, index, j, time, price, lot, not aggressive, terminal,
                                       int(leg.order.order_id), msg.order.agent_id, leg.order.agent_id])
                    executed += lot
                    proceeds += lot*price
                if aggressive:
                    require(executed == msg.filled_volume <= msg.order.volume and proceeds == msg.execution_price,
                            "Native aggressive fill proceeds or realized quantity differ from priced legs.")
                q += executed
                cash += proceeds
                passive += executed if not aggressive else 0

            reward, done = original_update(messages)
            require(before - actor.volume == q and 0 <= actor.active_volume <= actor.volume <= self.job.inventory,
                    "Native account inventory or outstanding orders do not reconcile.")
            if q:
                ref = integer(actor.reference_bid_price)
                require(abs((cash - q * ref) / self.job.inventory - reward) < 1e-12,
                        "An execution-message batch disagrees with native reward.")
            self.quantity += q
            self.passive += passive
            return reward, done

        actor.generate_order = orders
        actor.update_position_from_message_list = settlements

    def boundary(self, env, actor, info):
        live = env.lob.order_map_by_agent[actor.agent_id]
        outstanding = sum(env.lob.order_map[ident].volume for ident in live)
        require(outstanding == actor.active_volume and self.job.inventory - actor.volume == self.quantity,
                "Native booked orders or filled totals differ at a boundary.")
        self.boundaries.append([float(info["time"]), integer(actor.volume), integer(outstanding),
                               float(info["reward"]), bool(info["terminated"])])

    def play(self, env):
        job = self.job
        actor = env.agents[env.execution_agent_id]
        self.attach(actor)
        _, info = env.reset()
        strategic = env.agents["strategic_agent"]
        direction = str(strategic.direction).upper()
        ref = integer(env.lob.get_best_price("bid"))
        require(info["time"] == 0 and not info["terminated"] and info["volume"] == job.inventory and not self.calls,
                "The native reset did not stop at the pre-action warmed boundary.")
        self.boundary(env, actor, info)

        rewards = []
        for _ in range(HORIZON // CLOCK):
            _, reward, done, truncated, info = env.step()
            require(not truncated, "Native simulation truncated.")
            self.boundary(env, actor, info)
            rewards.append(float(reward))
            if done:
                break
        require(done and actor.volume == actor.active_volume == 0 and self.quantity == job.inventory
                and actor.reference_bid_price == ref
                and (actor.market_sells, actor.limit_sells) == (job.inventory - self.passive, self.passive)
                and abs(math.fsum(rewards) - float(info["reward"])) < 1e-12,
                "The native episode did not fully settle the expected parent or reward.")

        pov, rate = None, None
        if job.policy == POV:
            rate = actor.total_percent
            by_time = {}
            for fill in self.fills:
                by_time[fill[3]] = by_time.get(fill[3], 0) + fill[5]
            pov = [[d.time, d.observed_batches, d.external_lots, d.filled_lots, d.target_lots,
                    d.requested_lots, by_time.get(d.time, 0), d.terminal] for d in actor.decisions]
            require(actor.ledger.execution_lots == job.inventory and pov
                    and actor.ledger.external_lots == pov[-1][2],
                    "Native POV volume ledger does not reconcile with execution.")

        trace = dict(calls=self.calls, fills=self.fills, boundaries=self.boundaries, native_batches=self.batches,
                     scheduled_turns=list(SCENARIOS[job.scenario]),
                     realized_reversals=[asdict(turn) for turn in getattr(strategic, "transitions", ())],
                     pov_decisions=pov)
        summary = summarize_execution(job, ref, direction, trace, pov_rate=rate)
        return summary, trace


def evaluate_episode(job, *, models_root=MODELS_ROOT):
    """Execute one explicitly requested seed using the native RLTE event loop."""
    with closing(build_market(job, models_root=models_root)) as market:
        summary, trace = ExecutionRecord(job).play(market)
    return {"summary": summary, "trace": trace}
