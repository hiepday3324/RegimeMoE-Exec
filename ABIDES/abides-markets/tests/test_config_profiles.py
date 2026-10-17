from abides_markets.configs import rmsc04, xu2025


def _agent_counts(config):
    counts = {}
    for agent in config["agents"]:
        name = type(agent).__name__
        counts[name] = counts.get(name, 0) + 1
    return counts


def test_xu2025_population_profile():
    config = xu2025.build_config(seed=7, book_logging=False, log_orders=None)
    counts = _agent_counts(config)
    assert counts["AdaptiveMarketMakerAgent"] == 1
    assert counts["NoiseAgent"] == 300
    assert counts["ValueAgent"] == 100
    assert counts["MomentumAgent"] == 25
    assert config["stop_time"] > config["start_time"]


def test_rmsc04_default_market_maker_count_is_unchanged():
    config = rmsc04.build_config(seed=7, book_logging=False, log_orders=None)
    assert _agent_counts(config)["AdaptiveMarketMakerAgent"] == 2
