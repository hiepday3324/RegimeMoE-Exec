"""Test Dynamic isolation and event hooks without advancing a native simulator."""

from copy import deepcopy
import os
from pathlib import Path
from queue import PriorityQueue
import random
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

from regimemoe.environments.dynamic.dual_clock import DualClockObserver
from regimemoe.routing.temporal.dual_clock import DUAL_CLOCK, DualClockRoute


ROOT = Path(__file__).resolve().parents[1]


class DualClockIsolationTest(unittest.TestCase):
    def test_archive_free_initialization_and_inference(self):
        files = (
            "experiments/__init__.py",
            "experiments/dynamic/__init__.py",
            "experiments/dynamic/evaluate_dual_clock.py",
            "regimemoe/__init__.py",
            "regimemoe/common/__init__.py",
            "regimemoe/common/frozen_models.py",
            "regimemoe/routing/__init__.py",
            "regimemoe/routing/temporal/__init__.py",
            "regimemoe/routing/temporal/dual_clock.py",
            "regimemoe/environments/__init__.py",
            "regimemoe/environments/dynamic/__init__.py",
            "regimemoe/environments/dynamic/dual_clock.py",
            "regimemoe/environments/dynamic/dynamic_strategic.py",
            "rl_files/MOE.py",
            "rl_files/actor_critic.py",
            "simulation/market_gym.py",
            "simulation/agents.py",
            "limit_order_book/limit_order_book.py",
            "config/config.py",
            "initial_shape/noise_flow_65.npz",
        )
        with TemporaryDirectory(prefix="isolated-dual-clock-") as directory:
            target = Path(directory)
            for name in files:
                path = target / name
                path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / name, path)
            shutil.copytree(ROOT / "models", target / "models")
            source = """
import os
from pathlib import Path
import sys

root = Path.cwd()
assert not (root / "regime_market_runs").exists() and not (root / ".git").exists()

def guard(event, args):
    if event == "open" and isinstance(args[0], (str, bytes)):
        assert not {"regime_market_runs", ".git"} & set(Path(os.fsdecode(args[0])).parts), args[0]
    if event == "subprocess.Popen" and args[0]:
        assert Path(args[0]).name not in ("git", "git.exe")

sys.addaudithook(guard)

import numpy as np
from experiments.dynamic import evaluate_dual_clock
from regimemoe.environments.dynamic.dual_clock import SCENARIOS, DualClockObserver, build_market
from regimemoe.routing.temporal.dual_clock import DUAL_CLOCK, ORACLE, POLICIES, DynamicPolicy
from simulation.market_gym import Market

def forbidden(*args, **kwargs):
    raise AssertionError("Native event processing is forbidden in this test")

Market.reset = Market.step = Market.transition = forbidden
assert Path(evaluate_dual_clock.__file__).is_relative_to(root)
for inventory in (20, 60):
    for scenario, times in SCENARIOS.items():
        env = build_market(inventory, scenario, 0)
        assert env.agents["strategic_agent"].plan.effective_times == times
        assert env.agents["strategic_agent"].direction is None
        env.close()
    obs = np.zeros(27 + 2 * inventory, dtype=np.float32)
    obs[1] = 1
    for name in POLICIES:
        policy = DynamicPolicy(inventory, name, device="cpu")
        if name == DUAL_CLOCK:
            env = build_market(inventory, "S1", 0)
            observer = DualClockObserver(env, policy.router)
            assert observer.ticks == []
            env.close()
            initial = np.asarray([0, 1, 0, 0, 0, 0], dtype=np.float32)
            tick = policy.router.observe(0, initial, reset_features=np.zeros(3, np.float32))
            assert tick["boundary"] and tick["nomination"] in ("F", "A")
        expert, action = policy.decide(0, obs, oracle_direction="buy" if name == ORACLE else None)
        assert expert == ("F" if name == ORACLE else tick["nomination"] if name == DUAL_CLOCK else name[0])
        assert action.shape == (7,) and action.dtype == np.float32 and np.isfinite(action).all()
        if name == ORACLE:
            assert policy.decide(0, obs, oracle_direction="sell")[0] == "A"
        else:
            try:
                policy.decide(0, obs, oracle_direction="buy")
            except ValueError:
                pass
            else:
                raise AssertionError("A non-Oracle policy accepted a regime label")
"""
            env = dict(os.environ)
            env.pop("PYTHONPATH", None)
            result = subprocess.run([sys.executable, "-B", "-c", source], cwd=target, env=env,
                                    capture_output=True, text=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            result = subprocess.run([sys.executable, "-B", "-m", "experiments.dynamic.evaluate_dual_clock", "--help"],
                                    cwd=target, env=env, capture_output=True, text=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn(DUAL_CLOCK, result.stdout)

    def test_queue_peek_and_boundary_observation_order(self):
        route = DualClockRoute(20)
        temporal = route.temporal
        probability = Mock(wraps=temporal.probability)
        route.temporal = SimpleNamespace(window=3, normalize=temporal.normalize, probability=probability)
        log = SimpleNamespace(time_stamps=[], best_bid_prices=[], best_ask_prices=[],
                              market_buy=[], market_sell=[], bid_volumes=[], ask_volumes=[])

        def recorded_row(time):
            log.time_stamps.append(time)
            log.best_bid_prices.append(1000)
            log.best_ask_prices.append(1001)
            log.market_buy.append(1)
            log.market_sell.append(0)
            log.bid_volumes.append(np.array([2., 2., 2., 2., 2.]))
            log.ask_volumes.append(np.ones(5))

        for time in (-15, -5, 0):
            recorded_row(time)

        native_calls = []
        execution = SimpleNamespace(volume=20, reference_mid_price=1000.5, observation_book_levels=5)

        def native_get(time, lob):
            native_calls.append(time)
            lob.data.bid_volumes[-1] *= 0.5
            raw = np.zeros(67, dtype=np.float32)
            raw[0], raw[1], raw[-4] = time / 150, execution.volume / 20, 1.
            return raw

        execution.get_observation = native_get
        market = SimpleNamespace(execution_agent_id="rl_agent", lob=SimpleNamespace(data=log),
                                 agents={"rl_agent": execution, "strategic_agent": SimpleNamespace(transitions=[])})
        market.pq = PriorityQueue()
        rng = np.random.default_rng(123)
        market.agents["noise_agent"] = SimpleNamespace(rng=rng)
        observer = DualClockObserver(market, route)
        execution.get_observation(0, market.lob)
        observer._attach_agenda()
        self.assertEqual(native_calls, [0])
        self.assertEqual(observer.ticks[0]["compact_observation"][4], float(np.float32(1 / 3)))
        np.testing.assert_array_equal(log.bid_volumes[-1], np.ones(5))

        for logged, tick in ((4, 5), (10, 10)):
            recorded_row(logged)
            event = (tick, 1, "noise_agent")
            market.pq.put(event)
            rng_state = deepcopy(rng.bit_generator.state)
            python_rng = random.getstate()
            frozen_depth = tuple((x.tobytes(), y.tobytes()) for x, y in zip(log.bid_volumes, log.ask_volumes))
            record = observer._record

            def inspect_order(time, *args, **kwargs):
                self.assertEqual(time, tick)
                self.assertEqual(market.pq.queue[0], event)
                record(time, *args, **kwargs)

            observer._record = inspect_order
            self.assertEqual(market.pq.get(), event)
            observer._record = record
            self.assertEqual(rng.bit_generator.state, rng_state)
            self.assertEqual(random.getstate(), python_rng)
            self.assertEqual(tuple((x.tobytes(), y.tobytes()) for x, y in zip(log.bid_volumes, log.ask_volumes)), frozen_depth)
            self.assertIsNone(observer.ticks[-1]["probability_buy"])
            self.assertIsNone(observer.ticks[-1]["nomination"])
            self.assertEqual(native_calls, [0])
            probability.assert_not_called()

        events = [(15, -1, "observation_agent"), (15, 0, "rl_agent"), (15, 2, "strategic_agent")]
        for event in reversed(events):
            market.pq.put(event)
        self.assertEqual(market.pq.get(), events[0])
        execution.get_observation(15, market.lob)
        self.assertEqual(observer.ticks[-1]["compact_observation"][4], float(np.float32(1 / 3)))
        probability.assert_called_once()
        self.assertEqual([tick["time"] for tick in observer.ticks], [0, 5, 10, 15])
        self.assertEqual(native_calls, [0, 15])
        self.assertEqual([market.pq.get(), market.pq.get()], events[1:])
        execution.volume = 0
        execution.get_observation(18, market.lob)
        self.assertEqual(native_calls, [0, 15, 18])
        self.assertEqual(len(observer.ticks), 4)
        probability.assert_called_once()


if __name__ == "__main__":
    unittest.main()
