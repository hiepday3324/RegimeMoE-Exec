
"""Validation-only instance taps for order, observation and accounting evidence."""
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
import json
import math

import numpy as np

from compatibility_adapter import CLOCK, HORIZON, SCENARIOS, CompatibleMarket, construct_native, make_market
from limit_order_book.limit_order_book import Cancellation, LimitOrder, MarketOrder
from simulation.market_gym import Market


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def plain(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.random.Generator):
        return value.bit_generator.state
    raise TypeError(f"Cannot checksum {type(value)}")


def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=plain).encode("utf-8")


def fingerprint(value):
    return sha256(encoded(value)).hexdigest()


def array_stamp(values):
    return [list(values.shape), values.dtype.str, sha256(values.tobytes()).hexdigest()]


def order_record(order, normalize):
    return (order.type, normalize(order.agent_id), order.time, getattr(order, "side", None),
            getattr(order, "price", None), getattr(order, "volume", None), getattr(order, "order_id", None))


def replay_order(spec, owner):
    kind, identity, time, side, price, volume, order_id = spec
    check(identity == "execution", "The held order tape contains a background order.")
    if kind == "limit":
        return LimitOrder(owner, side, price, volume, time)
    if kind == "market":
        return MarketOrder(owner, side, volume, time)
    if kind == "cancellation":
        return Cancellation(owner, order_id, time)
    raise ValueError(f"Unexpected native heuristic order on the held tape: {kind}")


def reference_market(lots, scenario, seed):
    env = Market.__new__(Market)
    construct_native(env, lots, scenario, seed, "rl_agent")
    return env


def replay_tape(env, policy, tape):
    """Drive the original RL observation path with the same heuristic order lists.

    Install test methods on the sole execution account. Leave native accounting
    and get_observation intact. No RL action, extra account or extra event is used.
    """
    actor = env.agents[env.execution_agent_id]
    rows = {call["time"]: call["orders"] for call in tape}
    check(len(rows) == len(tape), "Execution tape has duplicate call times.")

    def orders(lob, time, action):
        check(action is None and time in rows, f"Unexpected held-order event at {time}.")
        return [replay_order(spec, actor.agent_id) for spec in rows[time]]

    def sl_next(time, event):
        check(time == 0 and event == actor.agent_id, "Unexpected SL reference scheduling callback.")
        return HORIZON, actor.priority, actor.agent_id

    actor.generate_order = orders
    if policy == "SL":
        actor.new_event = sl_next


class Trace:
    def __init__(self, env, mode):
        self.env = env
        self.owner = env.execution_agent_id
        self.actor = env.agents[self.owner]
        self.noise = env.agents["noise_agent"]
        self.strategic = env.agents["strategic_agent"]
        self.mode = mode
        self.events, self.order_batches, self.noise_draws = [], [], []
        self.observations, self.exec_calls, self.turns, self.steps = [], [], [], []
        self.fills = []
        self.qty = self.cash = self.pnl = self.market_qty = self.limit_qty = 0
        self.callback = None
        self.diagnostic_end = None
        self._attach()

    def agent(self, name):
        return "execution" if name == self.owner else name

    def queue(self):
        return sorted((t, p, self.agent(a)) for t, p, a in self.env.pq.queue)

    def account(self):
        a = self.actor
        return [a.volume, a.active_volume, a.cummulative_reward, a.market_sells, a.limit_sells]

    def book(self):
        lob = self.env.lob
        return {"orders":[order_record(lob.order_map[i], self.agent) for i in sorted(lob.order_map)],
                "prices":{side:[[p, list(q)] for p, q in levels.items()] for side, levels in lob.price_map.items()},
                "volumes":{side:list(levels.items()) for side, levels in lob.price_volume_map.items()},
                "ownership":{self.agent(a):sorted(ids) for a, ids in lob.order_map_by_agent.items()},
                "update_n":lob.update_n, "last_order_time":lob.time, "logged_orders":len(lob.data.orders)}

    def last_depth(self):
        data = self.env.lob.data
        return [array_stamp(side[-1]) for side in (data.bid_volumes, data.ask_volumes)]

    def random_state(self):
        return [fingerprint(rng.bit_generator.state) for rng in (self.noise.np_random, self.strategic.rng)]

    def _attach(self):
        # All taps are bound to this instance. The reset loop attaches to the
        # actual freshly initialized native LOB and priority queue before use.
        env, actor, strategic, noise = self.env, self.actor, self.strategic, self.noise
        transition = env.transition
        execute = actor.generate_order
        update = actor.update_position_from_message_list
        noise_generate = noise.generate_order
        strategic_generate = strategic.generate_order

        def transition_tap(action=None):
            if not self.events:
                self._attach_book()
            self.callback = None
            result = transition(action)
            observation, reward, terminated, info = result
            expected_callback = "omitted" if self.mode == "negative" else "applied"
            check(self.callback == expected_callback, "Wrong number of native observation effects in one transition.")
            self.steps.append(dict(time=info["time"], reward=reward, terminated=terminated, info=info,
                                   native_observation=array_stamp(observation) if self.owner == "rl_agent" else None))
            check(self.events[-1][0] == info["time"], "Native observation time differs from the stopping event.")
            return result

        def execution_tap(lob, time, **kwargs):
            call = dict(time=time, bid=lob.get_best_price("bid"), ask=lob.get_best_price("ask"),
                        before=self.account(), outstanding=sorted(lob.order_map_by_agent[self.owner]),
                        direction=str(strategic.direction), depth=self.last_depth(),
                        arg=array_stamp(kwargs["action"]) if kwargs.get("action") is not None else None)
            orders = execute(lob=lob, time=time, **kwargs)
            call.update(orders=[order_record(o, self.agent) for o in orders or ()],
                        reference_bid=actor.reference_bid_price)
            check(time != 0 or call["reference_bid"] == call["bid"], "Wrong native reference bid.")
            self.exec_calls.append(call)
            return orders

        def update_tap(messages):
            result = update(messages)
            lob = env.lob
            outstanding = sum(lob.order_map[i].volume for i in lob.order_map_by_agent[self.owner])
            check(0 <= actor.active_volume == outstanding <= actor.volume <= actor.initial_volume,
                  "Native account and outstanding order map do not reconcile.")
            check(actor.initial_volume == actor.volume + self.qty and
                  (actor.market_sells, actor.limit_sells) == (self.market_qty, self.limit_qty),
                  "Inventory or priced fill totals do not reconcile.")
            check(math.isclose(actor.cummulative_reward, self.pnl / actor.initial_volume,
                               abs_tol=1e-12, rel_tol=0), "Priced fill legs do not reproduce native reward.")
            return result

        def noise_tap(lob, time):
            before = self.random_state()[0]
            depth = self.last_depth()
            orders = noise_generate(lob=lob, time=time)
            self.noise_draws.append(dict(index=len(self.events)-1, time=time, pre_rng=before, depth=depth,
                post_rng=self.random_state()[0], waiting_time=noise.waiting_time,
                orders=[order_record(o, self.agent) for o in orders or ()]))
            return orders

        def strategic_tap(lob, time):
            turning = hasattr(strategic, "plan") and time in strategic.plan.effective_times
            if turning:
                before = self._turn_state()
            orders = strategic_generate(lob=lob, time=time)
            if turning:
                after = self._turn_state()
                check(before == after, "Direction reversal changed account, orders, LOB, queue or RNG before matching.")
                turn = asdict(strategic.transitions[-1])
                side = "ask" if turn["direction_after"] == "buy" else "bid"
                check(orders[0].side == side and orders[0].volume == 1 and orders[1].volume == 2,
                      "The native reversal generated orders with the wrong direction or pressure.")
                self.turns.append(dict(event_index=len(self.events)-1, preserved_state=before, **turn))
            return orders

        env.transition = transition_tap
        actor.generate_order = execution_tap
        actor.update_position_from_message_list = update_tap
        noise.generate_order = noise_tap
        strategic.generate_order = strategic_tap
        if self.owner == "rl_agent":
            original = actor.get_observation

            def observation_tap(time, lob):
                before = self._before_observation()
                values = original(time, lob)
                self._record_observation(before, "applied")
                return values

            actor.get_observation = observation_tap
        else:
            original = env.depth_effect.apply

            def observer_tap(lob):
                before = self._before_observation()
                if self.mode == "negative":
                    self._record_observation(before, "omitted")
                else:
                    original(lob)
                    self._record_observation(before, "applied")

            env.depth_effect.apply = observer_tap

    def _turn_state(self):
        return dict(book_sha256=fingerprint(self.book()), account=self.account(), queue_sha256=fingerprint(self.queue()),
                    rng=self.random_state(), depth=self.last_depth())

    def _before_observation(self):
        lob, a = self.env.lob, self.actor
        data = lob.data
        sides = (data.bid_volumes, data.ask_volumes)
        check(not np.shares_memory(sides[0][-1], sides[1][-1]), "Bid and ask depth rows share storage.")
        if len(sides[0]) >= 2:
            check(all(not np.shares_memory(side[-1], side[-2]) for side in sides), "Adjacent depth rows share storage.")
        levels = 5
        refs = [side[-1] for side in sides]
        return dict(time=self.events[-1][0], terminating_event=self.events[-1][2], book_sha256=fingerprint(self.book()),
                    queue=self.queue(), account=self.account(), direction=str(self.strategic.direction),
                    quote=[lob.get_best_price("bid"), lob.get_best_price("ask")], rng=self.random_state(),
                    noise_events=self.noise.n_events, noise_waiting_time=self.noise.waiting_time,
                    depth_time=data.time_stamps[-1], depth_before=[ref.copy().tolist() for ref in refs],
                    alias=[bool(np.shares_memory(ref[:levels], ref)) for ref in refs],
                    array_ids=[id(ref) for ref in refs], ref=a.reference_bid_price)

    def _record_observation(self, before, mode):
        check(self.callback is None, "Native observation side effect was applied twice.")
        self.callback = mode
        after = self._before_observation()
        fields = ("quote", "book_sha256", "queue", "account", "direction", "rng", "depth_time",
                  "noise_events", "noise_waiting_time", "array_ids", "alias")
        check(all(before[k] == after[k] for k in fields), "An observation altered nondepth market state or changed ownership.")
        check(all(raw[5:] == end[5:] for raw, end in zip(before["depth_before"], after["depth_before"])),
              "The observer changed depth outside the original first five columns.")
        price = before["quote"][0] if before["time"] == 0 else before["ref"]
        data = {k:v for k,v in before.items() if k not in ("ref","array_ids")}
        self.observations.append(dict(**data, reference_bid=price, depth_after=after["depth_before"], mode=mode))

    def _attach_book(self):
        lob = self.env.lob
        get = self.env.pq.get
        process = lob.process_order_list

        def get_tap(*args, **kwargs):
            time, priority, agent = get(*args, **kwargs)
            self.events.append((time, priority, self.agent(agent), str(self.strategic.direction), self.actor.volume))
            return time, priority, agent

        def process_tap(orders):
            submitted = [order_record(order, self.agent) for order in orders]
            received = process(orders)
            batch = len(self.order_batches)
            output = [self._message(message, batch, i) for i,message in enumerate(received)]
            self.order_batches.append(dict(event_index=len(self.events)-1, submitted=submitted, matched=output))
            return received

        self.env.pq.get = get_tap
        lob.process_order_list = process_tap

    def _message(self, message, batch, index):
        kind = message.type
        if kind == "limit":
            return kind, self.agent(message.agent_id), message.order_id, message.side, message.price, message.volume
        if kind == "market":
            order = message.order
            legs = [(self.agent(leg.order.agent_id), leg.order.order_id, leg.order.price, leg.filled_volume,
                     leg.partial_fill) for fills in message.passive_fills.values() for leg in fills]
            check(sum(leg[3] for leg in legs) == message.filled_volume and
                  sum(leg[2]*leg[3] for leg in legs) == message.execution_price,
                  "Realized market fill volume and proceeds differ from priced legs.")
            for j, (owner, identifier, price, volume, partial) in enumerate(legs):
                aggressor = order.agent_id == self.owner
                if aggressor or owner == "execution":
                    check(aggressor != (owner == "execution"), "Unexpected execution self-trade.")
                    check(order.side == ("bid" if aggressor else "ask"), "Unexpected execution-side fill.")
                    ref = self.actor.reference_bid_price
                    self.qty += volume
                    self.cash += price * volume
                    self.pnl += (price - ref) * volume
                    self.market_qty += volume if aggressor else 0
                    self.limit_qty += volume if not aggressor else 0
                    self.fills.append(dict(key=[batch,index,j], time=order.time, price=price, lots=volume,
                             mode="market" if aggressor else "limit", terminal=aggressor and order.time == HORIZON,
                             passive_order_id=identifier, partially_filled_resting_order=partial, reference_bid=ref))
            return kind, order_record(order, self.agent), legs, message.filled_volume, message.execution_price, message.partial_fill
        if kind == "cancellation":
            return kind, order_record(message.order, self.agent), message.price, message.side, message.volume
        if kind == "modification":
            return kind, order_record(message.order, self.agent), message.old_volume, message.new_volume
        if kind == "cancellation_by_price_volume":
            return (kind, order_record(message.order, self.agent), message.price, message.filled_volume,
                    message.partial_fill, [self._message(item,batch,index) for item in message.affected_orders])
        raise ValueError(f"Unknown native message {kind}")

    def detached_noise(self):
        """Same RNG and pending timestamp as the next queued noise event, before intervening book updates."""
        noise = deepcopy(self.noise)
        next_time = next(t for t,_,agent in self.queue() if agent == "noise_agent")
        pre_rng, pre_book = noise.np_random.bit_generator.state, fingerprint(self.book())
        orders = type(noise).generate_order(noise, lob=self.env.lob, time=next_time)
        check(fingerprint(self.book()) == pre_book and self.random_state()[0] == fingerprint(pre_rng),
              "Detached NoiseAgent draw modified the live market.")
        return dict(time=next_time, rng_before=fingerprint(pre_rng), rng_after=fingerprint(noise.np_random.bit_generator.state),
            waiting_time=noise.waiting_time, orders=[order_record(o, self.agent) for o in orders or ()])

    def finish(self):
        a = self.actor
        times = [row["time"] for row in self.observations]
        terminal_time = times[-1]
        final = self.steps[-1]
        done = bool(final["terminated"])
        active_times = times[:-1] if done else times
        check(times[0] == 0 and active_times == list(range(0, CLOCK * len(active_times), CLOCK)),
              "An active observation did not follow the original 15-second clock.")
        check(len(times) == len(self.steps) and sum(row["terminated"] for row in self.steps) == int(done),
              "Wrong transition or tail callback count.")
        if done:
            check(a.volume == a.active_volume == 0 and self.qty == a.initial_volume and
                  not self.env.lob.order_map_by_agent[self.owner], "A completed execution account still holds live inventory.")
            check(len({tuple(fill["key"]) for fill in self.fills}) == len(self.fills), "Duplicate priced fill record.")
            check(math.isclose(sum(s["reward"] for s in self.steps), final["info"]["reward"], abs_tol=1e-12, rel_tol=0),
                  "Native step rewards do not sum to cumulative reward.")
        return dict(observations=self.observations, events=self.events, order_batches=self.order_batches, noise_draws=self.noise_draws,
                    executed_reversals=self.turns, execution_calls=self.exec_calls, steps=self.steps, priced_parent_fills=self.fills,
                    final_queue=self.queue(), final_rng=self.random_state(), final_book_hash=fingerprint(self.book()),
                    final_account=self.account(), cash=self.cash, reference_price_ticks=self.exec_calls[0]["reference_bid"] if self.exec_calls else None,
                    reward=final["info"]["reward"], settled_t=terminal_time, done=done, filled_lots=self.qty,
                    terminal_lots=sum(f["lots"] for f in self.fills if f["terminal"]),
                    detached_noise=self.diagnostic_end)
