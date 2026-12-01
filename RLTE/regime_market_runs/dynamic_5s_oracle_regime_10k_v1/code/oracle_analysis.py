
"""Read all sealed Oracle partitions and compute matched-episode diagnostics."""
from collections import Counter
from contextlib import ExitStack
import csv
import gzip
import io
import json
import sys
from uuid import uuid4

import numpy as np

from oracle_io import (BENCHMARK, BOOTSTRAPS, BOOT_SEED, CELLS, CONTROLS, FIDELITY, MANIFESTS, NEW, OWNER, POLICIES,
                       PROTOCOL, SCHEDULES, SEEDS, TOTAL, code_pins, now, read, require, seal, sha)
from oracle_diagnostics import EVENT_FIELDS, OracleRouting, matched_delay, original_hybrid_metrics, profile_rows, store_profile
from oracle_statistics import comparisons, paired_equalities, reward_summary, simultaneous
from oracle_storage import ARCHIVED, atomic, baselines, historical_read, load, shard_entries
from reward10k_protocol import BATCH as OLD_BATCH, POLICIES as OLD_POLICIES
from run_oracle import lock_owner, registration

E_FIELDS=("inventory","scenario","policy","seed","initial_regime","final_regime","native_reward","decision_count",
          "executed_reversals","strategic_events","completion_seconds","passive_fill_share","total_filled_lots","terminal_inventory",
          "termination_reason","native_horizon_liquidation","reset_sha256","schedule_sha256","terminal_observation_sha256")
ANALYSIS=MANIFESTS/"oracle_analysis_complete.json"


def csv_table(path,rows):
    require(rows,"Empty statistical output.")
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with atomic(path,text=True) as stream:
        out=csv.DictWriter(stream,fieldnames=fields,lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def csv_zip_writer(stack,path,fields):
    binary=stack.enter_context(atomic(path))
    raw=stack.enter_context(gzip.GzipFile(filename="",mode="wb",fileobj=binary,compresslevel=1,mtime=0))
    # Detach the UTF-8 wrapper before the outer atomic file flushes its descriptor.
    wrapper=io.TextIOWrapper(raw,encoding="utf-8",newline="")
    def finish():
        wrapper.flush()
        wrapper.detach()
    stack.callback(finish)
    writer=csv.writer(wrapper,lineterminator="\n")
    writer.writerow(fields)
    return writer


def profile_controls(lot,scenario,seeds,profile,episode):
    m=len(OLD_POLICIES)
    for i in range(0,len(seeds),OLD_BATCH):
        block=seeds[i:i+OLD_BATCH]
        part=historical_read(lot,scenario,i,block,("episodes","decisions"))
        for p in range(len(block)):
            for j,pr in enumerate(ARCHIVED):
                row=part["episodes"][p*m+pr]
                require(row.tobytes()==episode[i+p,j].tobytes(),"Control episode reads differ within the same sealed archive.")
                a=int(row["first_decision"])
                b=a+int(row["decisions"])
                store_profile(profile,i+p,j,row,part["decisions"][a:b])


def process_cell(lot,scenario,seeds,reference,entries,episode_rows,event_rows):
    route={p:OracleRouting(lot,scenario,p,SCHEDULES[scenario]) for p in NEW}
    profile=dict(inventory=np.zeros((len(seeds),4,31),dtype=np.uint8),
                 settled=np.zeros((len(seeds),4,31),dtype=float),
                 observed=np.zeros((len(seeds),4,31),dtype=bool))
    profile_controls(lot,scenario,seeds,profile,reference)
    new=[]
    epi_count,decision_count=0,0
    condition=f"{lot}/{scenario}"
    for header,path in entries:
        i=header["index"]
        count=len(header["seeds"])
        require(i==epi_count//2 and seeds[i:i+count]==header["seeds"],f"Incomplete/shifted Oracle shard grid: {condition}")
        data=load(path,header,reference[i:i+count])
        epi,steps,events=(data[k] for k in ("episodes","decisions","events"))
        reset_left,reset_right=epi["first_decision"].reshape(-1,2).T
        require(data["observations"][reset_left].tobytes()==data["observations"][reset_right].tobytes()
                and steps["action"][reset_left].tobytes()==steps["action"][reset_right].tobytes()
                and np.array_equal(steps["expert"][reset_left],steps["expert"][reset_right]),
                f"Matched Oracle initial observation or action differs: {condition}/{i}")
        epi_count+=len(epi)
        decision_count+=len(steps)
        new.append(epi.reshape(-1,2))
        end=np.cumsum(epi["executed_reversals"],dtype=np.int64)
        start=end-epi["executed_reversals"]
        for j,row in enumerate(epi):
            r_i,new_policy=divmod(j,2)
            policy=NEW[new_policy]
            p=int(row["first_decision"])
            length=int(row["decisions"])
            outcomes=steps[p:p+length]
            store_profile(profile,i+r_i,new_policy+2,row,outcomes)
            route[policy].episode(row,outcomes,events[start[j]:end[j]],event_rows)
            a=int(outcomes["volume_before"][0])
            b=int(outcomes["volume_after"][-1])
            early=not bool(row["native_terminal_liquidation"])
            episode_rows.writerow((lot,scenario,policy,int(row["seed"]),"BUY" if row["initial_buy"] else "SELL",
                "BUY" if row["final_buy"] else "SELL",float(row["reward"]),length,int(row["executed_reversals"]),
                int(row["strategic_events"]),float(row["completion_seconds"]),float(row["passive_fill_share"]),a-b,b,
                "native early full completion" if early else "native horizon liquidation",int(not early),
                *(row[k].decode("ascii") for k in ("reset_sha256","schedule_sha256","terminal_observation_sha256"))))
    require(epi_count==2*len(seeds),"Incorrect Oracle episode count.")
    cohort=np.concatenate((reference,np.concatenate(new,axis=0)),axis=1)
    truth=cohort["initial_buy"][:,0]
    require((cohort["initial_buy"]==truth[:,None]).all()
            and (cohort["seed"]==np.asarray(seeds)[:,None]).all(),"Condition pairing differs from archived controls.")
    for label in NEW:
        expected=int(cohort["decisions"][:,POLICIES.index(label)].sum())
        actual=sum(route[label].counts[0])+sum(route[label].counts[1])
        require(expected==actual,f"Routing observations not all accounted for: {condition}/{label}")
    return (cohort,profile_rows(lot,scenario,profile,truth),
            [x for p in NEW for x in route[p].routing_rows()],[x for p in NEW for x in route[p].switching_rows()],
            matched_delay(route[NEW[0]],route[NEW[1]]),epi_count,decision_count)


def rewards(cohort,lot,scenario):
    rows=[]
    buy=cohort["initial_buy"][:,0]
    for label,valid in (("ALL",np.ones(len(buy),dtype=bool)),("BUY",buy),("SELL",~buy)):
        for i,policy in enumerate(POLICIES):
            e=cohort[valid,i]
            rows.append(dict(condition=f"{lot}/{scenario}",inventory=lot,scenario=scenario,policy=policy,initial_regime=label,
                source="sealed archived original control" if policy in CONTROLS else "new native Oracle",
                **reward_summary(e["reward"]),mean_observation_count=float(e["decisions"].mean()),
                mean_completion_seconds=float(e["completion_seconds"].mean()),
                median_completion_seconds=float(np.median(e["completion_seconds"])),
                mean_passive_fill_share=float(e["passive_fill_share"].mean()),
                mean_executed_reversals=float(e["executed_reversals"].mean()),
                native_horizon_liquidations=int(e["native_terminal_liquidation"].sum()),
                native_early_completions=int((~e["native_terminal_liquidation"]).sum()),
                total_filled_lots=lot*len(e)-int(e["terminal_inventory"].sum()),
                mean_terminal_inventory=float(e["terminal_inventory"].mean())))
    return rows


def path_with_evidence(directory,name):
    path=directory/name
    return path,path.relative_to(OWNER).as_posix()


def analyze():
    require(not ANALYSIS.exists(),"An analysis has already been sealed for this Oracle evaluation.")
    registration()
    roster=read(SEEDS)
    record=read(PROTOCOL)
    file_paths=list(shard_entries())
    require(all(path.is_file() for _,path in file_paths),"Oracle evaluation is incomplete; no statistical results published.")
    attempts=[read(f) for f in (OWNER/"attempts").glob("execution_*.json")]
    verified=[a for a in attempts if a["status"]=="rollouts_complete" and a["committed_native_episodes"]==TOTAL]
    require(len(verified)>=1 and all(x["frozen_after"]==read(MANIFESTS/"model_identity_manifest.json")["identity"]["in_memory"]
            for x in verified),"Missing intact frozen-model completion evidence.")
    attempt=uuid4().hex
    outputs={k:OWNER/k/f"analysis_{attempt}" for k in ("episodes","routing","statistics")}
    for p in outputs.values():
        p.mkdir(exist_ok=False)
    analysis_start=MANIFESTS/f"analysis_registration_{attempt}.json"
    seal(analysis_start,dict(protocol_sha256=sha(PROTOCOL),source_sha256=code_pins(),
        declared_family=record["protocol"]["analysis"],outcomes_read_before_this_registration=False,started_at=now()))
    baseline,published=baselines()
    reward_rows=[]
    pairs=[]
    maxima=[]
    bridges={}
    diagnostics=[]
    routes,sw=original_hybrid_metrics()
    delays=[]
    trail={}
    total,decision_total=0,0
    with ExitStack() as stack:
        episodes_file=outputs["episodes"]/"oracle_episode_results.csv"
        episodes=stack.enter_context(atomic(episodes_file,text=True))
        ep_writer=csv.writer(episodes,lineterminator="\n")
        ep_writer.writerow(E_FIELDS)
        event_file=outputs["routing"]/"oracle_executed_reversal_ledger.csv.gz"
        event_writer=csv_zip_writer(stack,event_file,EVENT_FIELDS)
        for cell_index,(lot,scenario) in enumerate(CELLS):
            cell=f"{lot}/{scenario}"
            roster_cells=roster["evaluation"][cell]
            cell_paths=[(header,path) for header,path in file_paths if (header["lots"],header["scenario"])==(lot,scenario)]
            e,obs,r,s,dly,n,steps=process_cell(lot,scenario,roster_cells,baseline[cell],cell_paths,ep_writer,event_writer)
            total+=n
            decision_total+=steps
            trail[cell]=dict(matched_seeds=len(roster_cells),new_native_episodes=n,observed_new_decisions=steps,
                             new_policy_counts={k:n//2 for k in NEW},exact_matched_oracle_initial_actions=len(roster_cells))
            reward_rows.extend(rewards(e,lot,scenario))
            diagnostics.extend(obs)
            routes.extend(r)
            sw.extend(s)
            delays.append(dly)
            bridges[cell]=paired_equalities(e["reward"],lot)
            contrasts,maximum=comparisons(lot,scenario,e["reward"],e["initial_buy"][:,0],published[cell],cell_index)
            pairs.extend(contrasts)
            maxima.append(maximum)
            print(f"[analysis] {cell}: {n:,} new episodes, checked actions, inventory and all five paired contrasts",flush=True)
        require(total==TOTAL and len(trail)==6,"Incomplete matched Oracle evaluation.")
    critical=simultaneous(pairs,maxima)
    stats=outputs["statistics"]
    csv_table(stats/"oracle_policy_means.csv",[r for r in reward_rows if r["initial_regime"]=="ALL"])
    csv_table(stats/"oracle_reward_comparisons.csv",pairs)
    csv_table(stats/"oracle_reward_by_regime.csv",reward_rows)
    csv_table(stats/"oracle_inventory_diagnostics.csv",diagnostics)
    csv_table(outputs["routing"]/"oracle_routing_metrics.csv",routes)
    csv_table(outputs["routing"]/"oracle_switching_metrics.csv",sw)
    csv_table(outputs["routing"]/"oracle_matched_confirmation_delay.csv",delays)
    intervals=stats/"bootstrap_intervals.json"
    seal(intervals,dict(replicates=BOOTSTRAPS,rng_seed=BOOT_SEED,familywise_level=.95,family_size=30,max_statistic_critical=critical,
         family=record["protocol"]["contrast_family"],methods=record["protocol"]["analysis"],
         paired_identity_proof=bridges,original_hybrid_vs_g_excluded_from_new_family=True,comparisons=pairs))
    file_list=sorted(p for root in outputs.values() for p in root.iterdir() if p.is_file())
    seal(ANALYSIS,dict(status="PASS",native_episodes=total,new_decisions=decision_total,expected_native_episodes=TOTAL,
        archived_controls_per_policy=60000,conditions=trail,bootstrap_critical=critical,analysis_registration_sha256=sha(analysis_start),
        analysis_registration=analysis_start.relative_to(OWNER).as_posix(),protocol_sha256=sha(PROTOCOL),registered_attempt=attempt,
        artifacts_sha256={p.relative_to(OWNER).as_posix():sha(p) for p in file_list},
        native_partitions_sha256={p.relative_to(OWNER).as_posix():sha(p) for _,p in file_paths},
        completed_at=now()))
    print(f"[analysis] {total:,} new native episodes, {decision_total:,} new decisions, 30 simultaneous intervals",flush=True)


if __name__=="__main__":
    with lock_owner():
        analyze()
