
"""Read the sealed controls and independently reconstruct the new native archive."""
from collections import Counter
from contextlib import ExitStack, closing
from hashlib import sha256
import csv
import json
import math
import sqlite3
import zlib

import numpy as np

from benchmark_integrity import DIAG, EP, MAN, ROOT, RUNS, require, read, seal, sha
from benchmark_inputs import native_ticks, rows
from benchmark_protocol import (
    CELLS, CONTROL_OWNERS, DYNAMIC, DYNAMIC_OWNER, EXTERNAL, HORIZON, LOTS, MATCHED, N_MAIN, RATES,
    SCENARIOS, STATIONARY, WORKERS, cohort, family,
)

METRICS = ("reward_ticks","reward","initial_buy","natural","elapsed","executed","passive","aggressive","terminal",
           "regular","regular_aggressive","market_requests","limit_requests","terminal_requests","external",
           "share_total","share_external","realized_turns")
ARCHIVES = EP/"execution_archives"
SUMMARY_PREFIX = {"Stationary":"stationary", "Dynamic":"dynamic"}


def archive_for(lot,scenario):
    if scenario=="Stationary":
        return RUNS/CONTROL_OWNERS[lot]/"episodes.csv"
    return DYNAMIC_OWNER/"episodes/native_episode_summary.csv"


def policies(scenario):
    return EXTERNAL+(STATIONARY if scenario=="Stationary" else DYNAMIC)


def source_for(lot,scenario,policy):
    if policy in EXTERNAL:
        return "new external benchmark", f"episodes/{SUMMARY_PREFIX[family(scenario)]}_episode_records.csv"
    return "sealed archival control",archive_for(lot,scenario).relative_to(ROOT).as_posix()


def open_readonly(path):
    return sqlite3.connect(path.resolve().as_uri()+"?mode=ro&immutable=1",uri=True)


def native_archive_rows(receipt):
    require(receipt["status"]=="PASS" and receipt["main_started"]==receipt["main_completed"]==N_MAIN
            and not receipt["failed"] and not receipt["duplicate_starts"] and receipt["no_inflight_jobs"],
            "A complete 240,000-episode native receipt is required.")
    for shard in range(WORKERS):
        path = ARCHIVES/f"worker_{shard:02d}.sqlite3"
        require(sha(path)==receipt["worker_archive_sha256"][path.name],"A main archive changed.")
        with closing(open_readonly(path)) as db:
            require(db.execute("PRAGMA quick_check").fetchone()==("ok",),"Invalid worker SQLite archive.")
            for job_id,inv,scenario,policy,seed,status,started,finished,summary,trace,trace_hash,error in db.execute(
                    "SELECT job_id,inventory,scenario,policy,seed,status,started_utc,finished_utc,summary_json,trace,trace_sha256,"
                    "failure FROM episodes ORDER BY job_id"):
                require(status=="complete" and error is None and started and finished and started<=finished,
                        "An abandoned or failed native start remains.")
                raw = zlib.decompress(trace)
                data = json.loads(summary)
                require(sha256(raw).hexdigest()==trace_hash and (inv,scenario,policy,seed)==
                        (data["inventory"],data["scenario"],data["policy"],data["seed"]),
                        "A stored archive identity or execution trace digest differs.")
                yield shard,job_id,data,json.loads(raw),trace_hash


def independently_reconstruct(summary,tape):
    q,policy,scenario = (summary[k] for k in ("inventory","policy","scenario"))
    fills = tape["fills"]
    require(len({tuple(f[:3]) for f in fills})==len(fills) and
            all(0<=f[3]<=summary["completion_s"] and type(f[4]) is int and type(f[5]) is int and f[5]>0
                and f[7]==(not f[6] and f[3]==HORIZON) for f in fills),"Invalid unique, timed native priced legs.")
    qty = sum(f[5] for f in fills)
    cash = sum(f[4]*f[5] for f in fills)
    passive = sum(f[5] for f in fills if f[6])
    terminal = sum(f[5] for f in fills if f[7])
    ticks = cash-q*summary["reference_bid"]
    require(qty==q==summary["executed_lots"] and cash==summary["execution_proceeds_ticks"]
            and passive==summary["passive_lots"] and q-passive==summary["aggressive_lots"]
            and terminal==summary["terminal_liquidation_lots"] and q-terminal==summary["regular_lots"]
            and q-passive-terminal==summary["regular_aggressive_lots"] and summary["remaining_inventory"]==0
            and ticks==summary["reward_ticks"] and abs(ticks/q-summary["native_reward"])<1e-12,
            "Independent native fill, cash and inventory reconstruction failed.")
    boundaries = tape["boundaries"]
    require(len(boundaries)>=2 and boundaries[0][:4]==[0,q,0,0] and
            boundaries[-1]==[summary["completion_s"],0,0,summary["native_reward"],True]
            and all(0<=row[2]<=row[1]<=q and not row[4] for row in boundaries[:-1])
            and [b[0] for b in boundaries[:-1]]==list(range(0,15*(len(boundaries)-1),15))
            and all(next_b[1]<=b[1] for b,next_b in zip(boundaries,boundaries[1:])),
            "Saved warmed/terminal boundaries or native inventory conservation differ.")
    calls = tape["calls"]
    expected = [0] if policy=="SL" else list(range(0,min(int(summary["completion_s"]),135)+1,15))
    expected += [150] if terminal else []
    require([c[0] for c in calls]==expected and len(calls)==summary["native_execution_calls"]
            and summary["natural_completion"]==(terminal==0)==(summary["completion_s"]<150),
            "Native action clock, terminal liquidation or natural completion differs.")
    orders = [(c[0],o) for c in calls for o in c[-1]]
    require(sum(o[3] for t,o in orders if o[0]=="limit")==summary["submitted_limit_lots"] and
            sum(o[3] for t,o in orders if o[0]=="market" and t<150)==summary["submitted_regular_market_lots"] and
            sum(o[3] for t,o in orders if o[0]=="market" and t==150)==summary["submitted_terminal_market_lots"]==terminal,
            "Requested and realized volume evidence are inconsistent.")
    realized = [r["effective_strategic_event_time"] for r in tape["realized_reversals"]]
    require(tape["scheduled_turns"]==list(SCENARIOS[scenario]) and
            len(tape["scheduled_turns"])==summary["scheduled_turns"] and realized==tape["scheduled_turns"][:len(realized)]
            and len(realized)==summary["realized_turns"],"Realized versus scheduled reversal coverage differs.")
    pov = tape["pov_decisions"]
    if policy=="Heuristic POV":
        p,n,d = RATES[q]
        require((summary["pov_total_percent"],summary["pov_external_numerator"],summary["pov_external_denominator"])==(p,n,d)
                and len(pov)==len(calls) and pov[0][2:7]==[0,0,0,0,0],"Frozen POV record or opening decision differs.")
        portion = q-terminal
        external = summary["external_realized_lots"]
        require(external==pov[-1][2] and portion*d<=external*n and passive==0 and
                summary["realized_regular_to_external"]==(portion/external if external else None) and
                summary["realized_regular_share_total"]==(portion/(external+portion) if external+portion else None),
                "POV pre-liquidation participation differs from the volume tape.")
        filled = 0
        for time,_,ext,pre,target,want,got,force in pov:
            require(pre==filled and target==min(q,ext*n//d) and
                    want==(q-filled if force else min(q-filled,max(0,target-filled))) and 0<=got<=want
                    and got==sum(f[5] for f in fills if f[3]==time) and force==(time==150),
                    "A stored causal POV decision does not reproduce from its exact volume cutoff.")
            filled += got
        require(filled==q,"POV recorded fills do not settle the parent.")
    else:
        require(pov is None and summary["external_realized_lots"] is None and summary["pov_total_percent"] is None,
                "A non-POV episode contains invented participation fields.")
    return len(fills),len(calls),len(boundaries)


def make_bank():
    return {(q,s,p):{name:np.full(MATCHED,np.nan,dtype=np.float64) for name in METRICS}
            for q,s in CELLS for p in policies(s)}


def put(bank,q,s,p,index,**values):
    cell = bank[q,s,p]
    require(np.isnan(cell["reward"][index]),f"Duplicate episode row: {(q,s,p,index)}")
    for name,value in values.items():
        if value is not None:
            cell[name][index] = value


def load_new(bank,indices,write):
    receipt = read(MAN/"native_complete.json")
    starts = Counter()
    tally = Counter()
    csv_files = {fam:EP/f"{prefix}_episode_records.csv" for fam,prefix in SUMMARY_PREFIX.items()}
    row_counts = Counter()
    with ExitStack() as stack:
        handles = {key:stack.enter_context(path.open("x",newline="",encoding="utf-8")) for key,path in csv_files.items()} if write else {}
        writers = {}
        for slot,job_id,a,tape,digest in native_archive_rows(receipt):
            q,s,p,seed = (a[k] for k in ("inventory","scenario","policy","seed"))
            pos = indices[cohort(q,s)][seed]
            require(p in EXTERNAL and slot==pos%WORKERS
                    and job_id==(CELLS.index((q,s))*len(EXTERNAL)+EXTERNAL.index(p))*MATCHED+pos,
                    "Durable archive IDs or seed slots differ from the prespecified roster.")
            f,c,b = independently_reconstruct(a,tape)
            tally.update(priced_parent_fills=f,native_execution_calls=c,boundary_rows=b)
            starts[q,s,p] += 1
            row_counts[family(s)] += 1
            put(bank,q,s,p,pos,reward_ticks=a["reward_ticks"],reward=a["native_reward"],
                initial_buy=a["initial_regime"]=="BUY",natural=a["natural_completion"],elapsed=a["completion_s"],
                executed=a["executed_lots"],passive=a["passive_lots"],aggressive=a["aggressive_lots"],
                terminal=a["terminal_liquidation_lots"],regular=a["regular_lots"],regular_aggressive=a["regular_aggressive_lots"],
                market_requests=a["submitted_regular_market_lots"],limit_requests=a["submitted_limit_lots"],
                terminal_requests=a["submitted_terminal_market_lots"],external=a["external_realized_lots"],
                share_total=a["realized_regular_share_total"],share_external=a["realized_regular_to_external"],
                realized_turns=a["realized_turns"])
            if write:
                report = dict(a,sqlite_archive=f"execution_archives/worker_{slot:02d}.sqlite3",
                              archive_row_id=job_id,trace_sha256=digest)
                key = family(s)
                if key not in writers:
                    writers[key] = csv.DictWriter(handles[key],list(report),lineterminator="\n")
                    writers[key].writeheader()
                writers[key].writerow(report)
    require(starts=={(q,s,p):MATCHED for q,s in CELLS for p in EXTERNAL} and
            row_counts=={"Stationary":60000,"Dynamic":180000},"New archive has missing or extra exact identities.")
    if write:
        seal(DIAG/"native_accounting_readback.json",dict(status="PASS",new_completed=N_MAIN,stationary=60000,dynamic=180000,
             workers=WORKERS,all_native_inventory_conserved=True,all_native_rewards_reconstructed=True,
             **tally,cell_counts={f"{q}/{s}/{p}":n for (q,s,p),n in sorted(starts.items())},
             exported_summary_sha256={p.name:sha(p) for p in csv_files.values()},native_receipt_sha256=sha(MAN/"native_complete.json")))
    print(f"[readback] 240,000 native records checked, {tally['priced_parent_fills']:,} unique priced fill legs",flush=True)


def load_archived(bank,indices):
    receipts = read(MAN/"source_identity.json")["source_receipts"]
    counts = Counter()
    for q in LOTS:
        owner = RUNS/CONTROL_OWNERS[q]
        require(sha(owner/"complete.json")==receipts[owner.name]["receipt_sha256"],"The authoritative Stationary receipt changed.")
        for row in rows(owner/"episodes.csv"):
            p = row["policy"].removesuffix(str(q))
            idx = indices[cohort(q,"Stationary")][int(row["seed"])]
            reward = float(row["reward"])
            passive = round(q*float(row["passive_fill_share"]))
            put(bank,q,"Stationary",p,idx,reward_ticks=native_ticks(reward,q),reward=reward,
                initial_buy=row["native_direction"].upper()=="BUY",natural=row["completed_before_horizon"]=="True",
                elapsed=float(row["completion_time"]),executed=q,passive=passive,aggressive=q-passive)
            counts[owner.name] += 1
    require(sha(DYNAMIC_OWNER/"complete.json")==receipts[DYNAMIC_OWNER.name]["receipt_sha256"],
            "The authoritative Dynamic receipt changed.")
    for row in rows(DYNAMIC_OWNER/"episodes/native_episode_summary.csv"):
        q,s,p = int(row["inventory"]),row["scenario"],row["policy"]
        idx = indices["Dynamic"][int(row["seed"])]
        reward = float(row["native_reward"])
        passive = round(q*float(row["passive_fill_share"]))
        terminal = int(row["liquidated_lots"])
        put(bank,q,s,p,idx,reward_ticks=native_ticks(reward,q),reward=reward,initial_buy=row["initial_regime"]=="BUY",
            natural=terminal==0,elapsed=float(row["completion_s"]),executed=q,passive=passive,
            aggressive=q-passive,terminal=terminal,regular=q-terminal,regular_aggressive=q-passive-terminal,
            realized_turns=int(row["executed_turns"]))
        counts[DYNAMIC_OWNER.name] += 1
    require(counts=={**{owner:50000 for owner in CONTROL_OWNERS.values()},DYNAMIC_OWNER.name:300000},
            "Archived sources were counted more or less than once.")
    print("[readback] 400,000 authoritative control rows joined without counting reproductions twice",flush=True)


def prepare(write=True):
    seedbook = read(MAN/"matched_seed_manifest.json")
    indices = {group:{seed:i for i,seed in enumerate(roster)} for group,roster in seedbook["seeds"].items()}
    bank = make_bank()
    load_new(bank,indices,write)
    load_archived(bank,indices)
    for q,s in CELLS:
        compare = bank[q,s,EXTERNAL[0]]["initial_buy"]
        for p in policies(s):
            data = bank[q,s,p]
            required = ["reward","reward_ticks","initial_buy","natural","elapsed","executed","passive","aggressive"]
            require(all(np.isfinite(data[name]).all() for name in required)
                    and np.array_equal(data["initial_buy"],compare) and (data["executed"]==q).all(),
                    "Exact archive joins, starting direction or common support check failed.")
    require(all(np.array_equal(bank[q,s,EXTERNAL[0]]["initial_buy"],bank[20,"S1",EXTERNAL[0]]["initial_buy"])
                for q,s in CELLS if s!="Stationary"),"Archived Dynamic starting direction is not common across cases.")
    return bank
