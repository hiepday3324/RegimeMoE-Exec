"""Use the sealed pilot's native adapter with boundary-only frozen scoring."""
from dataclasses import dataclass
import math

from df_io import A, CLOCK, DUAL, F, G, HORIZON, O, P, SCENARIOS, bind, require
import dc_native as pilot
from dc_features import BinaryRoute, CompactHistory, nominate

EXECUTION_CLOCKS={policy:CLOCK for policy in P}
FIXED={G:"G",F:"F",A:"A"}


class BoundaryRoute:
    """Update the exact 5s histories and score only on original 15s decisions."""
    def __init__(self,lot,kind,models):
        require(kind==DUAL,"Unexpected boundary-only classifier configuration.")
        self.static=models.static[lot]
        self.temporal=models.temporal5[lot]
        self.history=CompactHistory(lot)
        self.last_time=None
        self.temporal_calls=0

    def update(self,time,causal_input,*,reset_features=None):
        first=self.last_time is None
        require(first==(time==0) and (not first or reset_features is not None) and
                (first or time==self.last_time+5),"The independent causal history missed or repeated a 5s observation.")
        self.last_time=time
        values=self.history.observe(causal_input)[self.temporal.window]
        if first:
            p=float(self.static.predict(reset_features)[2])
        elif time % CLOCK:
            # This is only a history input. The pilot tape stores no predicted
            # regime or nomination when it has no classification result.
            return time,math.nan,None,values.copy()
        else:
            p=float(self.temporal.probability(values))
            self.temporal_calls+=1
        return time,p,nominate(p),values.copy()


@dataclass(frozen=True)
class Job:
    lots:int
    scenario:str
    seed:int
    source:str
    probe:bool=False
    reference:bool=False

    @property
    def key(self):
        marker="/probe" if self.probe else "/continuous-smoke-reference" if self.reference else ""
        return f"{self.lots}/{self.scenario}/{self.seed}/{self.source}{marker}"

    @property
    def plan(self):
        return pilot.schedule(self.seed,self.scenario)


def jobs(lot,sc,seeds,policies=P,*,probe=False,reference=False):
    require(sc in SCENARIOS and all(p in P for p in policies),"A policy or scenario is outside the registered five.")
    require((not probe or not reference) and (not reference or policies==(DUAL,)) and
            (not probe or all(p in (G,O) for p in policies)),"A smoke observer role was used on an unrelated policy.")
    return [Job(lot,sc,int(s),p,probe,reference) for s in seeds for p in policies]


def environment(job):
    require(job.source in P,"Unexpected final native policy.")
    return pilot.dynamic.make_dynamic_strategic_market(job.lots,job.plan)


_pilot_ctor=bind(pilot.Episode.__init__,dict(pilot.Episode.__init__.__globals__,
    POLICIES=P,CLOCK=EXECUTION_CLOCKS,PRACTICAL=(DUAL,),DUAL=DUAL,BinaryRoute=BoundaryRoute,
    environment=environment))


class Episode(pilot.Episode):
    def __init__(self,job,inspect,models):
        require(not job.reference or (job.source==DUAL and inspect and not job.probe),
                "Continuous scoring is confined to deterministic DualClock preflight.")
        _pilot_ctor(self,job,inspect,models)
        if job.reference:
            self.router=BinaryRoute(job.lots,pilot.DUAL,models)

    def boundary_choice(self,nomination):
        if self.job.source in FIXED:
            return FIXED[self.job.source]
        return super().boundary_choice(nomination)

    def step(self,action):
        result=super().step(action)
        if result[-1] and self.router is not None and not self.job.reference:
            require(self.router.temporal_calls==self.index-1,
                    "The frozen Temporal model must score exactly once per later native execution boundary.")
        return result


def worker(pipe,inspect,models):
    ctor=lambda job,mode:Episode(job,mode,models)
    run=bind(pilot.original.worker,dict(pilot.original.worker.__globals__,RewardEpisode=ctor))
    run(pipe,inspect)


_pool_init=bind(pilot.Pool.__init__,dict(pilot.Pool.__init__.__globals__,worker=worker))
_run=bind(pilot.rollout,dict(pilot.rollout.__globals__,CLOCK=EXECUTION_CLOCKS))


class Pool(pilot.Pool):
    def __init__(self,n,models,*,inspect=False):
        _pool_init(self,n,models,inspect=inspect)


def rollout(pool,experts,cohort,*,inspect=False,cache=True):
    require(all(j.source in P and (inspect or not (j.reference or j.probe)) for j in cohort),
            "Main execution accepts only the five exact frozen policies.")
    return _run(pool,experts,cohort,inspect=inspect,cache=cache)


fingerprint=pilot.fingerprint

