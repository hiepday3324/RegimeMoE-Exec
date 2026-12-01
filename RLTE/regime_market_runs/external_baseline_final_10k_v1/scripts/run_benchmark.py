
"""Preflight and durable eight-worker orchestration for the fixed episode roster."""
from dataclasses import asdict
from contextlib import closing
from pathlib import Path
import csv
import fcntl
from hashlib import sha256
import json
import multiprocessing
import signal
import sqlite3
import sys
import time
import traceback
import zlib

from benchmark_integrity import DIAG, EP, MAN, OWNER, now, read, require, seal, sha
from benchmark_inputs import guard_runtime, rows
from benchmark_protocol import CELLS, EXTERNAL, MATCHED, N_MAIN, WORKERS, cohort
from native_execution import Job, ExecutionRecord, build, configuration_identity, frozen_rates, preflight_market

ARCHIVES = EP/"execution_archives"
SMOKE = DIAG/"smoke"
SEEDS = MAN/"matched_seed_manifest.json"
PREFLIGHT = MAN/"preflight_results.json"
LAUNCH = MAN/"main_registration.json"
DONE = MAN/"native_complete.json"

DDL = """
CREATE TABLE IF NOT EXISTS episodes(
    job_id INTEGER PRIMARY KEY,
    inventory INTEGER NOT NULL,
    scenario TEXT NOT NULL,
    policy TEXT NOT NULL,
    seed INTEGER NOT NULL,
    status TEXT NOT NULL CHECK(status IN ('started','complete','failed')),
    started_utc TEXT NOT NULL,
    finished_utc TEXT,
    summary_json TEXT,
    trace BLOB,
    trace_sha256 TEXT,
    failure TEXT,
    UNIQUE(inventory,scenario,policy,seed)
);
"""


def encoded(data):
    return json.dumps(data,separators=(",",":"),allow_nan=False).encode()


def make_rosters(seeds,smoke=False):
    slots = [[] for _ in range(WORKERS)]
    for idx in range(1 if smoke else MATCHED):
        for cell,(lot,scenario) in enumerate(CELLS):
            seed = seeds["smoke_seed"] if smoke else seeds["seeds"][cohort(lot,scenario)][idx]
            for n,policy in enumerate(EXTERNAL):
                sid = cell*len(EXTERNAL)+n
                job_id = sid if smoke else sid*MATCHED+idx
                slots[(sid if smoke else idx)%WORKERS].append(Job(job_id,lot,scenario,policy,seed))
    return slots


def path_for(folder,slot):
    return folder/f"worker_{slot:02d}.sqlite3"


def db(path,write=False):
    if write:
        conn = sqlite3.connect(path,isolation_level=None,timeout=60)
        require(conn.execute("PRAGMA journal_mode=WAL").fetchone()[0]=="wal","Worker requires durable WAL journaling.")
        conn.execute("PRAGMA synchronous=FULL")
        conn.execute("PRAGMA temp_store=MEMORY")
        conn.execute(DDL)
    else:
        conn = sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True,timeout=60)
        conn.execute("PRAGMA query_only=ON")
    return conn


def identity(job):
    return job.id,job.inventory,job.scenario,job.policy,job.seed


def progress(folder,rosters):
    counts = []
    for slot,jobs in enumerate(rosters):
        allowed = {j.id:identity(j) for j in jobs}
        path = path_for(folder,slot)
        finished = {}
        if path.exists():
            with closing(db(path)) as conn:
                for row in conn.execute("SELECT job_id,inventory,scenario,policy,seed,status,trace_sha256,failure FROM episodes"):
                    require(allowed.get(row[0])==row[:5],f"A worker journal contains an unregistered job: {row[:5]}")
                    require(row[5]=="complete" and bool(row[6]) and row[7] is None,
                            f"An interrupted or failed native episode requires review and will not be repeated: {row[:6]}")
                    finished[row[0]] = row[6]
        counts.append(finished)
    return counts


def worker(folder,slot,jobs,finished,stop,counts,rates,expected,limit):
    baseline = configuration_identity()
    with closing(db(path_for(folder,slot),write=True)) as conn:
        scheduled = 0
        for job in jobs:
            if stop.is_set() or (limit is not None and scheduled>=limit):
                break
            if job.id in finished:
                continue
            scheduled += 1
            record = ExecutionRecord(job)
            # Commit here before running the first native event. Even an abrupt
            # termination leaves a start marker and cannot cause a duplicate.
            conn.execute("INSERT INTO episodes(job_id,inventory,scenario,policy,seed,status,started_utc) "
                         "VALUES(?,?,?,?,?,'started',?)",(*identity(job),now()))
            try:
                env = build(job,rates)
                summary,tape = record.play(env)
                env.close()
                if expected is not None:
                    side,bid = expected[job.inventory,job.scenario,job.seed]
                    require(summary["initial_regime"]==side and (bid is None or summary["reference_bid"]==bid),
                            "New initial regime or warmed bid differs from its matched controls.")
                raw = encoded(tape)
                row = conn.execute("UPDATE episodes SET status='complete',finished_utc=?,summary_json=?,trace=?,trace_sha256=? "
                                   "WHERE job_id=? AND status='started'",
                                   (now(),encoded(summary).decode(),zlib.compress(raw,1),sha256(raw).hexdigest(),job.id))
                require(row.rowcount==1,"A completion failed to bind to its one durable start.")
                counts[slot] += 1
            except BaseException as error:
                stop.set()
                failure = encoded(dict(job=asdict(job),error=str(error),traceback=traceback.format_exc(),
                                       execution=record.evidence())).decode()
                conn.execute("UPDATE episodes SET status='failed',finished_utc=?,failure=? WHERE job_id=? AND status='started'",
                             (now(),failure,job.id))
                raise
        if baseline!=configuration_identity():
            stop.set()
            raise RuntimeError("A worker modified a protected native global configuration.")
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")


def matching_reference():
    expected = {}
    for row in rows(DIAG/"archived_initial.csv"):
        key = (int(row["inventory"]),row["scenario"],int(row["seed"]))
        require(key not in expected,"Repeated archived initial matching key.")
        expected[key] = (row["initial_regime"],float(row["reference_bid"]) if row["reference_bid"] else None)
    require(len(expected)==80000,"Archived starting market coverage differs from the 80,000 design cells and seeds.")
    return expected


def dispatch(folder,rosters,rates,expected=None,limit=None):
    states = progress(folder,rosters)
    total = sum(map(len,rosters))
    prior = sum(map(len,states))
    tag = "main" if folder==ARCHIVES else "smoke"
    ctx = multiprocessing.get_context("fork")
    stop = ctx.Event()
    counts = ctx.Array("i",[len(x) for x in states],lock=False)
    start = time.monotonic()
    last = start

    def pause(signum,frame):
        stop.set()

    handles = {sig:signal.signal(sig,pause) for sig in (signal.SIGINT,signal.SIGTERM)}
    active = []
    try:
        for slot,jobs in enumerate(rosters):
            p = ctx.Process(target=worker,args=(folder,slot,jobs,states[slot],stop,counts,rates,expected,limit))
            p.start()
            active.append(p)
        while any(p.is_alive() for p in active):
            for p in active:
                p.join(.25)
                if p.exitcode not in (None,0):
                    stop.set()
            mark = time.monotonic()
            if mark-last>=30:
                complete = sum(counts)
                speed = (complete-prior)/max(mark-start,.1)
                hours = (total-complete)/max(speed,.01)/3600
                print(f"[{tag}] {complete:,}/{total:,} complete, {speed:.1f}/s, estimated {hours:.2f} h remaining",flush=True)
                last = mark
        require(all(p.exitcode==0 for p in active),"Native worker failed. Its durable episode record and error are preserved.")
    finally:
        stop.set()
        for p in active:
            p.join()
        for sig,handler in handles.items():
            signal.signal(sig,handler)
    end = progress(folder,rosters)
    elapsed = time.monotonic()-start
    print(f"[{tag}] Durable completed episodes {sum(map(len,end)):,}/{total:,}; this segment ran {elapsed:.1f} s",flush=True)
    return end


def trace_rows(folder):
    for slot in range(WORKERS):
        path = path_for(folder,slot)
        with closing(db(path)) as conn:
            for job_id,status,data,detail,digest in conn.execute(
                    "SELECT job_id,status,summary_json,trace,trace_sha256 FROM episodes ORDER BY job_id"):
                require(status=="complete",f"Non-completed record in {path.name}.")
                raw = zlib.decompress(detail)
                require(sha256(raw).hexdigest()==digest,"Saved execution tape does not match its recorded hash.")
                yield slot,job_id,json.loads(data),json.loads(raw),digest


def archive_schema():
    return dict(status="LOCKED",format="Eight independent lossless SQLite 3 archives. All times in seconds, all prices in native ticks.",
        episode_identity=["inventory","scenario","policy","seed"],database_table="episodes",
        episode_lifecycle="A full-synchronous WAL transaction records the start before reset and the successful outcome after settlement.",
        recovery="Skip completed keys on resumption. SIGINT/SIGTERM drains active episodes. Any active start left by an abrupt stop is held for review.",
        summary="summary_json contains all exact native scalars, estimated from the original matched account fills and environment metadata.",
        trace_encoding="zlib-compressed UTF-8 JSON; trace_sha256 applies to the uncompressed JSON bytes.",
        trace={
            "boundaries":["time","remaining_lots","outstanding_lots","cumulative_native_reward","terminated"],
            "calls":["time","pre_action_bid","pre_action_ask","remaining_lots_before","outstanding_lots_before","requests"],
            "requests":["order_type","side","price_if_limit","lots_if_market_or_limit","resting_id_if_cancel"],
            "fills":["native_batch_index","message_index","leg_index","aggressor_time","price","lots","passive","terminal",
                     "resting_order_id","aggressor_id","resting_owner_id"],
            "pov_decisions":["time","processed_native_batches","causal_external_lots","filled_lots_before","target_lots",
                             "requested_lots","realized_lots","native_terminal"],
            "realized_reversals":["requested_switch_time","effective_strategic_event_time","direction_before","direction_after"],
            "scheduled_turns":"Intended native scenario timestamps; some events are censored by completion.",
        },failure="The failed episode identity, exception, traceback and available native trace prefix are retained with the start.",
        missing="Only POV receives participation fields. Other strategies have JSON null / blank CSV fields.",
        tie="Execution reward integer ticks are the exact priced-fill cash delta, before normalization by the initial parent.")


def preflight(rates,seeds):
    require(not PREFLIGHT.exists(),"Preflight was already sealed. Main evaluation uses that receipt.")
    settings = read(MAN/"configuration_manifest.json")
    jobs = make_rosters(seeds,smoke=True)
    require(sum(map(len,jobs))==settings["smoke_starts"]==24<=settings["smoke_cap"]==192,"Invalid smoke roster.")
    for group in jobs:
        for job in group:
            preflight_market(job,rates,settings["native_pressure"])
    SMOKE.mkdir(exist_ok=True)
    require(not any(SMOKE.iterdir()),"An earlier smoke attempt must be reviewed before repeating any start.")
    midpoint = dispatch(SMOKE,jobs,rates,limit=1)
    require(sum(map(len,midpoint))==WORKERS,"First smoke tranche did not complete.")
    end = dispatch(SMOKE,jobs,rates)
    results = list(trace_rows(SMOKE))
    require(len(results)==sum(map(len,end))==24 and len({r[1] for r in results})==24
            and len({(record["initial_regime"],record["reference_bid"]) for _,_,record,_,_ in results})==1
            and all(end[slot][key]==digest for slot,state in enumerate(midpoint) for key,digest in state.items()),
            "Smoke simulation, duplicate-free resumption or matched initialization failed.")
    schema = MAN/"archive_schema.json"
    seal(schema,archive_schema())
    seal(PREFLIGHT,dict(status="PASS",native_smoke_starts=24,main_episode_starts=0,workers=WORKERS,smoke_cap=192,
         smoke_seed=seeds["smoke_seed"],smoke_seed_source=seeds["smoke_seed_source"],
         resumable_smoke="One durable completion per worker reopened without repeating a start; the remaining 16 completed.",
         smoke_db_sha256={path_for(SMOKE,n).name:sha(path_for(SMOKE,n)) for n in range(WORKERS)},
         matched_seed_manifest_sha256=sha(SEEDS),frozen_policy_identity_sha256=sha(MAN/"frozen_policy_identity.json"),
         schema_sha256=sha(schema),verified_at=now()))
    print("[preflight] PASS 24 full smoke episodes, two-stage archive recovery, all cells and frozen configurations",flush=True)


def main(rates,seeds):
    pre = read(PREFLIGHT)
    require(pre["status"]=="PASS" and pre["native_smoke_starts"]==24 and pre["matched_seed_manifest_sha256"]==sha(SEEDS)
            and pre["frozen_policy_identity_sha256"]==sha(MAN/"frozen_policy_identity.json")
            and pre["schema_sha256"]==sha(MAN/"archive_schema.json"),"The minimal preflight did not qualify this exact run.")
    require(not DONE.exists(),"All main episodes are already complete.")
    script_pins = {f:sha(OWNER/"scripts"/f) for f in ("run_benchmark.py","native_execution.py","benchmark_protocol.py",
                                                       "benchmark_inputs.py","benchmark_integrity.py")}
    admission = dict(status="LOCKED",main_episodes=N_MAIN,workers=WORKERS,pinned_scripts_sha256=script_pins,
                     preflight_sha256=sha(PREFLIGHT),matched_manifest_sha256=sha(SEEDS),
                     configuration_sha256=sha(MAN/"configuration_manifest.json"),
                     frozen_policy_sha256=sha(MAN/"frozen_policy_identity.json"),
                     primary_registration_sha256=sha(MAN/"statistical_registration.json"))
    if LAUNCH.exists():
        saved = read(LAUNCH)
        require(all(saved[key]==value for key,value in admission.items()),"Cannot resume with different scientific inputs or code.")
    else:
        seal(LAUNCH,dict(admission,started_at=now()))
    jobs = make_rosters(seeds)
    require(sum(map(len,jobs))==N_MAIN,"The main roster is incomplete.")
    print("[main] Running the fixed 240,000-episode SL/TWAP/POV roster on eight CPU simulator workers",flush=True)
    states = dispatch(ARCHIVES,jobs,rates,expected=matching_reference())
    total = sum(map(len,states))
    if total!=N_MAIN:
        print(f"[main] Graceful pause. {total:,} results are durable; an authorized resume will skip completed episodes.",flush=True)
        return
    guard_runtime()
    digests = {}
    for slot in range(WORKERS):
        path = path_for(ARCHIVES,slot)
        with closing(db(path)) as connection:
            require(connection.execute("PRAGMA integrity_check").fetchone()==("ok",),"A main archive failed integrity_check.")
        require(not path.with_name(path.name+"-wal").exists() or path.with_name(path.name+"-wal").stat().st_size==0,
                "An archive still has uncommitted WAL data.")
        digests[path.name] = sha(path)
    seal(DONE,dict(status="PASS",main_completed=total,main_started=total,validation_smoke_starts=24,
         worker_archive_sha256=digests,main_registration_sha256=sha(LAUNCH),workers=WORKERS,
         failed=0,duplicate_starts=0,no_inflight_jobs=True,completed_at=now()))
    print("[main] All 240,000 main episodes completed and all worker databases passed integrity checks",flush=True)


if __name__=="__main__":
    require(sys.dont_write_bytecode and len(sys.argv)==2 and sys.argv[1] in ("preflight","main"),"Use Python -B and a valid stage.")
    with (OWNER/"runtime/benchmark.lock").open("ab") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        guard_runtime()
        seed_manifest = read(SEEDS)
        require(seed_manifest["status"]=="LOCKED" and seed_manifest["global_history"]=="unverified",
                "Missing authorized locked evaluation cohort.")
        {"preflight":preflight,"main":main}[sys.argv[1]](frozen_rates(),seed_manifest)
