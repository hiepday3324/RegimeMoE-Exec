"""Paired reward inference using one 20,000-draw whole-seed bootstrap."""
from collections import defaultdict
import json

import numpy as np

from audit_data import ticks
from audit_io import BOOTSTRAPS, BOOT_SEED, CONDITIONS, EFFECTS, LOTS, MATCHES, POLICIES, STATS, require, seal, sha
from run_audit import REGISTRATION, table
from audit_io import read

REGIMES=("ALL","BUY","SELL")
QUANTILES=(.01,.05,.25,.5,.75,.95,.99)


def population(regimes,name):
    if name=="ALL":
        return np.ones(len(regimes),dtype=bool)
    return regimes if name=="BUY" else ~regimes


def sample_summary(values):
    a=np.asarray(values,dtype=float)
    require(len(a)>1 and np.isfinite(a).all(),"A reward contrast lacks eligible matched seeds.")
    q=np.quantile(a,QUANTILES)
    return dict(seeds=len(a),mean=float(a.mean()),sample_sd=float(a.std(ddof=1)),
                q01=q[0],q05=q[1],q25=q[2],median=q[3],q75=q[4],q95=q[5],q99=q[6],
                mean_at_or_below_q05=float(a[a<=q[1]].mean()),
                wins=int((a>0).sum()),losses=int((a<0).sum()),ties=int((a==0).sum()),
                win_rate=float((a>0).mean()),loss_rate=float((a<0).mean()),tie_rate=float((a==0).mean()))


class Bootstrap:
    def __init__(self,n):
        require(n==MATCHES,"Bootstrap input is not the prespecified whole-seed cohort.")
        rng=np.random.default_rng(BOOT_SEED)
        self.counts=np.zeros((BOOTSTRAPS,n),dtype=np.float64)
        for i in range(0,BOOTSTRAPS,256):
            top=min(BOOTSTRAPS,i+256)
            draw=rng.integers(0,n,size=(top-i,n))
            np.add.at(self.counts,(np.arange(i,top)[:,None],draw),1.)
        require((self.counts.sum(axis=1)==n).all(),"Invalid bootstrap seed draws.")

    def run(self,items,simultaneous=False):
        require(items,"No contrasts selected.")
        rows=[None]*len(items)
        groups=defaultdict(list)
        for index,(meta,v,mask) in enumerate(items):
            require(len(v)==len(mask)==MATCHES and np.isfinite(v[mask]).all(),"Invalid paired inputs.")
            groups[np.asarray(mask,dtype=bool).tobytes()].append(index)
        max_stats=np.zeros(BOOTSTRAPS)
        for ids in groups.values():
            mask=items[ids[0]][2]
            weights=self.counts[:,mask]
            size=weights.sum(axis=1)
            valid=size>0
            require(valid.all() or not simultaneous,"Empty primary-regime stratum in a bootstrap draw.")
            values=np.column_stack([items[i][1][mask] for i in ids])
            numerators=weights[valid] @ values
            boot=numerators/size[valid,None]
            limits=np.quantile(boot,[.025,.975],axis=0)
            for j,i in enumerate(ids):
                desc=sample_summary(values[:,j])
                rows[i]=dict(items[i][0],**desc,ci95_low=float(limits[0,j]),ci95_high=float(limits[1,j]),
                       simultaneous_ci95_low=None,simultaneous_ci95_high=None,
                       interval_type="whole-seed percentile; exploratory" if not simultaneous else "primary simultaneous + marginal",
                       bootstrap_replicates=int(valid.sum()))
                if simultaneous:
                    scale=desc["sample_sd"]/np.sqrt(desc["seeds"])
                    if scale>0:
                        max_stats=np.maximum(max_stats,np.abs((boot[:,j]-desc["mean"])/scale))
        threshold=float(np.quantile(max_stats,.95,method="higher")) if simultaneous else None
        if simultaneous:
            for row in rows:
                width=threshold*row["sample_sd"]/np.sqrt(row["seeds"])
                row["simultaneous_ci95_low"]=row["mean"]-width
                row["simultaneous_ci95_high"]=row["mean"]+width
        return rows,threshold


def term_value(data,lot,terms):
    cube=data[lot]
    return sum((w*ticks(cube[sc]["reward"][:,POLICIES.index(policy)],lot) for sc,policy,w in terms),
               np.zeros(MATCHES,dtype=np.int64))/lot


def item(data,meta):
    lot=meta["inventory"]
    mask=population(data[lot]["E1"]["initial_buy"][:,0],meta["initial_regime"])
    terms=meta["terms"]
    policies=" vs ".join(dict.fromkeys(term[1] for term in terms))
    cells="/".join(dict.fromkeys(term[0] for term in terms))
    return (dict(meta,terms=json.dumps(terms,ensure_ascii=False,separators=(",",":")),policy=policies,
            conditions=cells,unit="matched initialization seed",reward_units="native quote ticks per initial lot"),
            term_value(data,lot,terms),mask)


def stats(data,boot):
    plan=read(REGISTRATION)
    registered=plan["rows"]
    require(len(registered)==plan["family_size"] and plan["bootstrap_replicates"]==BOOTSTRAPS,
            "Primary family changed after registration.")
    primary,q=boot.run([item(data,x) for x in registered],simultaneous=True)
    primary_path=STATS/"primary_paired_comparisons.csv"
    table(primary_path,primary)
    seal(STATS/"bootstrap_intervals.json",dict(status="PASS",resamples=BOOTSTRAPS,seed=BOOT_SEED,
        family_size=len(primary),registration_sha256=sha(REGISTRATION),
        method=plan["interval"],max_statistic_critical_value=q,
        bootstrap_unit=plan["independent_unit"],shared_resample=plan["shared_resample"],
        simultaneous_table_sha256=sha(primary_path)))
    factorial=[r for r in primary if r["group"]=="factorial"]
    table(STATS/"factorial_reward_contrasts.csv",factorial)
    table(STATS/"clock_reversal_interaction.csv",[x for x in factorial if x["contrast"]=="interaction"])
    table(STATS/"expert_lookback_restoration_results.csv",[x for x in primary if x["contrast"] in
           ("E5−E2","E6−E4","E5−E1","E6−E3") and x["group"]!="specialization"])
    extra=[]
    absolute=[]
    level_intervals=[]
    bridges=[]
    mixtures=[]
    for lot in LOTS:
        cube=data[lot]
        truth=cube["E1"]["initial_buy"][:,0]
        outcomes=np.stack([ticks(cube[c]["reward"],lot) for c in CONDITIONS])
        mat={name:np.tensordot(e,outcomes,axes=(0,0)) for name,e in EFFECTS.items()}
        target=mat["E4−E1"]
        require(np.array_equal(target,mat["E2−E1"]+mat["E4−E2"])
            and np.array_equal(target,mat["E3−E1"]+mat["E4−E3"])
            and np.array_equal(mat["interaction"],mat["E4−E3"]-mat["E2−E1"]),"Exact integer-tick reward bridges fail.")
        for j,key in enumerate(POLICIES):
            for i,seed in enumerate(cube["E1"]["seed"][:,j]):
                bridges.append(dict(inventory=lot,seed=int(seed),policy=key,initial_regime="BUY" if truth[i] else "SELL",
                    units="tick lots",total_ticks=int(target[i,j]),stationary_clock_ticks=int(mat["E2−E1"][i,j]),
                    reversal_at_5s_ticks=int(mat["E4−E2"][i,j]),reversal_at_15s_ticks=int(mat["E3−E1"][i,j]),
                    dynamic_clock_ticks=int(mat["E4−E3"][i,j]),interaction_ticks=int(mat["interaction"][i,j])))
        for sc in CONDITIONS:
            z=cube[sc]
            for reg in REGIMES:
                mask=population(truth,reg)
                for j,key in enumerate(POLICIES):
                    r=z[mask,j]
                    absolute.append(dict(inventory=lot,condition=sc,policy=key,initial_regime=reg,unit="native episode",
                        **sample_summary(r["reward"]),positive_reward_rate=float(np.mean(r["reward"]>0)),
                        completed=int((r["terminal_inventory"]==0).sum()),completion_rate=float((r["terminal_inventory"]==0).mean()),
                        natural_completion_rate=float((~r["native_terminal_liquidation"]).mean()),
                        horizon_liquidation_rate=float(r["native_terminal_liquidation"].mean())))
                    level_intervals.append(({},z["reward"][:,j],mask))
                for other in ("G","F","A"):
                    if other=="G" and reg=="ALL":
                        continue
                    extra.append(item(data,dict(id=None,group="oracle_advantage",inventory=lot,contrast=f"Oracle−{other}",
                        terms=[[sc,POLICIES[3],1],[sc,other,-1]],initial_regime=reg)))
            if sc in ("E1","E2","E5"):
                pairs=(("BUY","F","G"),("SELL","A","G"),("BUY","F","A"),
                       ("SELL","A","F"),("SELL","F","G"),("BUY","A","G"))
                for reg,a,b in pairs:
                    if (reg,a,b) in (("BUY","F","G"),("SELL","A","G")):
                        continue
                    extra.append(item(data,dict(id=None,group="specialization",inventory=lot,contrast=f"{a}−{b}",
                        terms=[[sc,a,1],[sc,b,-1]],initial_regime=reg)))
        for reg in REGIMES[1:]:
            mask=population(truth,reg)
            for j,policy in enumerate(POLICIES):
                for tag,coeff in EFFECTS.items():
                    extra.append(item(data,dict(id=None,group="clock_by_initial_regime",inventory=lot,contrast=tag,
                        terms=[[sc,policy,int(n)] for sc,n in zip(CONDITIONS,coeff) if n],initial_regime=reg)))
                    values=mat[tag][:,j]
                    partial=int(values[mask].sum())
                    mixtures.append(dict(inventory=lot,policy=policy,contrast=tag,initial_regime=reg,
                         matched_seeds=len(mask),group_seeds=int(mask.sum()),weight=float(mask.mean()),
                         mean_in_group=partial/(mask.sum()*lot),weighted_contribution=partial/(len(mask)*lot),
                         numerator_tick_lots=partial,total_mean=float(values.mean()/lot),interpretation="observed initial-regime mixture"))
    secondary,_=boot.run(extra)
    means,_=boot.run(level_intervals)
    for row,mean in zip(absolute,means,strict=True):
        row["mean_marginal_ci95_low"]=mean["ci95_low"]
        row["mean_marginal_ci95_high"]=mean["ci95_high"]
    table(STATS/"absolute_reward_by_condition.csv",absolute)
    table(STATS/"stationary_reward_by_true_regime.csv",
          [r for r in absolute if r["condition"] in ("E1","E2","E5") and r["initial_regime"]!="ALL"])
    table(STATS/"reward_bridges.csv",bridges)
    table(STATS/"clock_effect_by_initial_regime.csv",[r for r in secondary if r["group"]=="clock_by_initial_regime"])
    table(STATS/"initial_regime_reward_mixture.csv",mixtures)
    table(STATS/"specialist_advantage_over_generalist.csv",[r for r in primary+secondary if r["group"]=="specialization"])
    table(STATS/"oracle_advantage_analysis.csv",[r for r in primary+secondary if r["group"].startswith("oracle_advantage")])
    return primary,absolute,secondary

