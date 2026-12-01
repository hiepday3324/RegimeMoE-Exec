"""Bind the finalized DualClock to the original native Stationary factory."""
from dataclasses import dataclass
from functools import lru_cache

from st_io import DUAL, LOTS, SCENARIO, bind, require
import df_native as final
from dc_native import dynamic, original
from pilot_config import stationary


@lru_cache(maxsize=8192)
def stationary_metadata(seed):
    # This empty plan is only used by the inherited validation and archive
    # code. It never configures the original Stationary market or router.
    return dynamic.materialize_schedule(seed)


@dataclass(frozen=True)
class Job:
    lots: int
    seed: int
    source = DUAL
    scenario = SCENARIO
    probe = False
    reference = False

    @property
    def key(self):
        return f"{self.lots}/{self.scenario}/{self.seed}/{self.source}"

    @property
    def plan(self):
        return stationary_metadata(self.seed)


def jobs(lot, seeds):
    require(lot in LOTS and len(seeds) == len(set(seeds)), "Invalid native Stationary episode identities.")
    return [Job(lot, int(seed)) for seed in seeds]


def environment(job):
    env = stationary(job.lots, job.seed)
    try:
        require(type(env.agents[dynamic.STRATEGIC_ID]) is dynamic.StrategicAgent
                and env.agents[dynamic.STRATEGIC_ID].forced_direction is None
                and not job.plan.effective_times,
                "The native Stationary factory did not produce an unforced constant-regime agent.")
        return env
    except BaseException:
        env.close()
        raise


_native_init = bind(final._pilot_ctor, dict(final._pilot_ctor.__globals__,
                                          POLICIES=(DUAL,), environment=environment))


class Episode(final.Episode):
    def __init__(self, job, inspect, models):
        require(type(job) is Job, "Only the finalized Stationary DualClock is executable.")
        _native_init(self, job, inspect, models)


def worker(pipe, inspect, models):
    def constructor(job, detailed):
        return Episode(job, detailed, models)

    native_worker = bind(original.worker, dict(original.worker.__globals__, RewardEpisode=constructor))
    native_worker(pipe, inspect)


_pool_init = bind(final._pool_init, dict(final._pool_init.__globals__, worker=worker))


class Pool(final.Pool):
    def __init__(self, n, models, *, inspect=False):
        _pool_init(self, n, models, inspect=inspect)


def rollout(pool, experts, cohort, *, inspect=False):
    require(all(type(job) is Job for job in cohort), "Only Stationary DualClock episodes may run.")
    return final.rollout(pool, experts, cohort, inspect=inspect, cache=not inspect)
