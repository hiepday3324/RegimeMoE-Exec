
"""Run exactly the prespecified 6,144 native POV development episodes."""
from dataclasses import asdict, dataclass
import csv
import fcntl
import json
import multiprocessing
import os
import sys
import traceback

from pov_integrity import CAL, DIAG, MAN, OWNER, SEALED, now, read, seal, sha
from pov_inputs import RATES, SCORE, TIE, SL_TWAP_SHA, guard_runtime_sources
from pov_rollout import play, pov_settlement
from pov_environment import LOTS, SCENARIOS, make_pov_market
from pov_calibration_math import analyze
from sl_twap_trace import check, encoded, fingerprint

JOURNALS = CAL/"worker_journals"
WORKERS = 8
ADMITTED = MAN/"calibration_jobs.json"
RECEIPT = CAL/"selection_receipt.json"


@dataclass(frozen=True)
class DevelopmentJob:
    inventory: int
    scenario: str
    total_percent: int
    seed: int


def episode(job):
    # One append stream per worker. Both start and completion are recorded for
    # every job. A failed worker never silently resubmits an already started key.
    path = JOURNALS/f"worker_{os.getpid()}.jsonl"
    identity = asdict(job)
    try:
        with path.open("ab") as stream:
            stream.write(encoded(dict(status="start",job=identity))+b"\n")
        env = make_pov_market(job.inventory,job.scenario,job.seed,job.total_percent)
        info,direction = play(env)
        outcome = pov_settlement(env,info,direction)
        env.close()
        row = dict(identity,**outcome)
        with path.open("ab") as stream:
            stream.write(encoded(dict(status="complete",record=row))+b"\n")
        return row
    except Exception as exc:
        with path.open("ab") as stream:
            stream.write(encoded(dict(status="failed",job=identity,error=str(exc),traceback=traceback.format_exc()))+b"\n")
        raise


def write_rows(path,rows):
    with path.open("x",encoding="utf-8",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def identity(row):
    return row["inventory"],row["scenario"],row["total_percent"],row["seed"]


def read_journals():
    started,complete = {},{}
    paths = sorted(JOURNALS.glob("worker_*.jsonl"))
    for path in paths:
        with path.open("rb") as stream:
            local = set()
            for line in stream:
                row = json.loads(line)
                if row["status"]=="start":
                    job = identity(row["job"])
                    check(job not in started, "Duplicate calibration simulator start.")
                    started[job] = path.name
                    local.add(job)
                elif row["status"]=="complete":
                    job = identity(row["record"])
                    check(job in local and job not in complete, "Calibration completion lacks its unique worker start.")
                    complete[job] = row["record"]
                else:
                    raise RuntimeError(f"A development worker recorded a failed episode in {path}.")
    check(set(started)==set(complete),"At least one registered development start did not complete.")
    return list(complete.values()),paths


def validation_gate():
    guard_runtime_sources()
    completed = read(DIAG/"validation_receipt.json")
    dev = read(MAN/"development_seed_manifest.json")
    val = read(MAN/"validation_seed_manifest.json")
    study = read(MAN/"configuration_manifest.json")
    check(completed["status"]=="PASS" and completed["starts"]==completed["completed"]==320<=completed["cap"]==512 and
          sha(MAN/"validation_seed_manifest.json")==completed["validation_seeds_sha256"] and
          sha(MAN/"validation_jobs.json")==completed["registered_jobs_sha256"] and
          all(sha(DIAG/k)==v for k,v in completed["evidence_sha256"].items()) and
          all(sha(OWNER/k)==v for k,v in completed["qualified_source_sha256"].items()) and
          sha(SEALED/"complete.json")==SL_TWAP_SHA,
          "Calibration is gated by the exact successful validation and sealed adapter identity.")
    check(dev["status"]=="PASS" and dev["role"]=="development" and dev["known_local_overlap"]==0 and
          len(set(dev["seeds"]))==study["development_seeds_per_cell"]==128 and
          not set(val["seeds"]).intersection(dev["seeds"]) and dev["global_history"]=="unverified",
          "Development cohort is invalid or overlaps validation.")
    check(study["development_episodes"]==6144 and study["calibration_workers"]==WORKERS and
          study["calibration_total_volume_percent"]==list(RATES) and study["selection"]==SCORE and study["tie_break"]==TIE,
          "The predeclared development plan differs.")
    return dev,completed


def run():
    dev,validated = validation_gate()
    check(not ADMITTED.exists() and not RECEIPT.exists() and not JOURNALS.exists(),
          "Calibration records already exist. Keep the original starts and results.")
    # Interleave all rates and markets per seed for similar worker workloads.
    jobs = [DevelopmentJob(inv,scenario,rate,seed) for seed in dev["seeds"] for inv in LOTS
            for scenario in SCENARIOS for rate in RATES]
    keys = {identity(asdict(job)) for job in jobs}
    check(len(jobs)==len(keys)==6144, "Calibration roster is not exactly the authorized grid.")
    seal(ADMITTED,dict(status="LOCKED",episodes=len(jobs),workers=WORKERS,grid=list(RATES),score=SCORE,tie_break=TIE,
         development_seeds_sha256=sha(MAN/"development_seed_manifest.json"),validation_receipt_sha256=sha(DIAG/"validation_receipt.json"),
         scenario_inventory_pairing="Same 128 seed identities across all inventories, scenarios and candidate rates.",
         roster_sha256=fingerprint([asdict(job) for job in jobs]), locked_at=now()))
    JOURNALS.mkdir()
    outputs = []
    print("[calibration] Starting 6,144 qualified native episodes on eight simulator workers",flush=True)
    with multiprocessing.get_context("fork").Pool(WORKERS) as pool:
        for i,row in enumerate(pool.imap_unordered(episode,jobs,chunksize=4),1):
            outputs.append(row)
            if i%768==0:
                print(f"[calibration] {i:,}/6,144 completed",flush=True)
    check(len(outputs)==len({identity(r) for r in outputs})==6144 and {identity(r) for r in outputs}==keys,
          "Development output does not reconcile with the admitted grid.")
    disk,journals = read_journals()
    check(len(journals)==WORKERS and len(disk)==6144 and
          fingerprint(sorted(outputs,key=identity))==fingerprint(sorted(disk,key=identity)),
          "Worker journals and in-memory results differ.")
    check(all(sha(OWNER/k)==v for k,v in validated["qualified_source_sha256"].items()),
          "Validated POV code changed during calibration.")
    exact = sorted(disk,key=identity)
    performance,scores,selected = analyze(exact,dev["seeds"])
    write_rows(CAL/"candidate_episode_records.csv",exact)
    write_rows(CAL/"candidate_performance.csv",performance)
    write_rows(CAL/"selection_scores.csv",scores)
    conditional = {row["scenario"] for row in performance}
    check(conditional==set(SCENARIOS) and len(performance)==48 and len(scores)==12,
          "The development analysis did not include every candidate and market.")
    artifacts = {p.relative_to(CAL).as_posix():sha(p) for p in (*journals,*(CAL/name for name in
                 ("candidate_episode_records.csv","candidate_performance.csv","selection_scores.csv")))}
    seal(RECEIPT,dict(status="PASS",started=6144,completed=6144,workers=WORKERS,conditions=len(performance),
         unique_development_seeds=128,no_duplicate_keys=True,selection=SCORE,tie_break=TIE,selected=selected,
         grid=list(RATES),statistic="Exact rational averages of the recorded native rewards, which are binary floats.",
         development_seed_manifest_sha256=sha(MAN/"development_seed_manifest.json"),
         preregistered_jobs_sha256=sha(ADMITTED),validation_receipt_sha256=sha(DIAG/"validation_receipt.json"),
         artifact_sha256=artifacts,checked_at=now()))
    for inventory,choice in selected.items():
        print(f"[selection] Strategic{inventory}: p={choice['total_percent']}%, rho={choice['external_coefficient']}, "
              f"mean native reward {choice['score']:+.9f}",flush=True)


if __name__=="__main__":
    check(sys.dont_write_bytecode and len(sys.argv)==1,"Use Python -B with the sealed development plan.")
    with (OWNER/"runtime/calibration.lock").open("ab") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
