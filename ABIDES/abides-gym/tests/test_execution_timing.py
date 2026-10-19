from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

root = Path(__file__).resolve().parents[2]
for name in ('abides-core', 'abides-markets', 'abides-gym'):
    sys.path.insert(0, str(root / name))

from abides_gym.envs.markets_execution_allocation import AllocationAgent
from abides_gym.execution.timing import book_readiness, summarize_boundaries


@pytest.mark.parametrize('book,now,expected', [
    ({'bids': [(100, 10)], 'asks': [], 'exchange_ts': 1}, 2, False),
    ({'bids': [(100, 10)], 'asks': [(100, 10)], 'exchange_ts': 1}, 2, False),
    ({'bids': [(100, 0)], 'asks': [(101, 10)], 'exchange_ts': 1}, 2, False),
    ({'bids': [(100, 10)], 'asks': [(101, 10)], 'exchange_ts': 3}, 2, False),
    ({'bids': [(100, 10)], 'asks': [(101, 10)], 'exchange_ts': 1}, 2, True),
])
def test_opening_readiness_requires_two_sided_positive_causal_book(book, now, expected):
    assert book_readiness(book, now)['ready_under_probe_criteria'] is expected


def test_book_freshness_threshold_is_explicit_and_does_not_mutate_book():
    book = {'bids': [(100, 10)], 'asks': [(101, 10)], 'exchange_ts': 1}
    assert book_readiness(book, 20)['ready_under_probe_criteria']
    limited = book_readiness(book, 20, max_age_ns=10)
    assert limited['two_sided_valid'] and not limited['within_requested_age_limit']
    assert book['exchange_ts'] == 1


def test_strict_grid_rejects_shifted_opening_and_short_final_period():
    assert summarize_boundaries(range(0, 23401, 300), 0, 23400, 300)['matches_full_session_grid']
    shifted = list(range(30, 23400, 300)) + [23400]
    result = summarize_boundaries(shifted, 0, 23400, 300)
    assert result['period_count'] == 78
    assert result['ends_at_market_close']
    assert not result['starts_at_market_open']
    assert not result['all_periods_full_length']
    assert not result['matches_full_session_grid']


def test_delayed_agent_wakeup_keeps_absolute_grid_and_clamps_deadline():
    scheduled = []
    agent = SimpleNamespace(
        mkt_open=1000, first_interval=30, mkt_close=2030,
        execution_window_ns=950, decision_interval_ns=300,
        current_time=1032, set_wakeup=scheduled.append,
        update_raw_state=lambda: None, get_raw_state=lambda: {},
        new_step_reset=lambda: None,
    )
    AllocationAgent.act_on_wakeup(agent)
    assert scheduled == [1330]  # the delayed 1032 does not shift the grid
    agent.current_time = 1930
    AllocationAgent.act_on_wakeup(agent)
    assert scheduled[-1] == 1980
    agent.current_time = 1980
    AllocationAgent.act_on_wakeup(agent)
    assert scheduled == [1330, 1980]  # no post-deadline Gym wakeup


def test_preflight_reports_exchange_and_observed_books_without_hiding_timing_failure():
    sys.path.insert(0, str(root))
    from check_execution_preflight import collect_report
    from abides_core.utils import str_to_ns
    from abides_gym.envs.markets_execution_allocation import OriginalGymAllocationEnv
    from abides_gym.execution.config import ExecutionConfig, market_environment_kwargs
    from abides_gym.execution.fixture import fixture_config

    env = OriginalGymAllocationEnv(**market_environment_kwargs('xu2025'))
    # Request every fixture update: bid/ask events can have equal timestamps.
    # The production 100ms throttle remains unchanged and may suppress a last
    # update without a later event; the diagnostic exposes that difference.
    env.extra_gym_agent_kvargs['subscribe_freq'] = 0
    config = ExecutionConfig(step_seconds=300, horizon_steps=78)
    env.background_config_pair = (lambda seed, **kw: fixture_config(
        seed, config, 30, market_close_ns=str_to_ns('16:00:00')
    ), {})
    try:
        report = collect_report(env, 17, full_day=True)
        opening = report['opening']
        assert opening['observed_readiness']['two_sided_valid']
        assert opening['live_exchange_two_sided_valid']
        assert opening['observed_matches_live_depth']
        assert report['actual_timing']['period_count'] == 78
        assert report['actual_timing']['ends_at_market_close']
        assert report['strict_timing_and_opening_status'] == 'FAIL'
        assert report['terminal_fill_receipt_drain_verified'] is False
    finally:
        env.close()


def test_market_close_before_requested_window_terminates_at_earlier_boundary():
    from abides_core.utils import str_to_ns
    from abides_gym.envs.markets_execution_allocation import OriginalGymAllocationEnv
    from abides_gym.execution.config import ExecutionConfig
    from abides_gym.execution.fixture import fixture_config

    close = str_to_ns('09:32:00')
    env = OriginalGymAllocationEnv(mkt_close='09:32:00', execution_window='00:10:00')
    config = ExecutionConfig()
    env.background_config_pair = (lambda seed, **kw: fixture_config(
        seed, config, 30, market_close_ns=close
    ), {})
    env.seed(17)
    env.reset()
    try:
        assert not env.step([0., 0., 0., 1.])[2]
        _, _, done, info = env.step([0., 0., 0., 1.])
        assert done
        assert info['timing']['transition_time_ns'] == close
        assert info['timing']['period_duration_ns'] == str_to_ns('00:00:30')
        assert info['timing']['termination_reason'] == 'deadline'
        with pytest.raises(RuntimeError, match='episode has ended'):
            env.step([0., 0., 0., 1.])
    finally:
        env.close()
