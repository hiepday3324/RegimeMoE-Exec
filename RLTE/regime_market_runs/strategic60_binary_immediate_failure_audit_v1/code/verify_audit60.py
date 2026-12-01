
"""Independent read-back of the diagnosis using the sealed source episode CSVs."""
from collections import Counter, defaultdict
import csv
import gzip
import sys

from PIL import Image

from audit60_io import (ANALYSIS, BENCHMARK, BINARY, DIAG, MANIFESTS, ORACLES, OWNER, POLICIES,
                        SEEDS, TABLES, now, read, require, seal, sha, verified)


def csv_rows(path):
    op=gzip.open if path.suffix==".gz" else open
    with op(path,"rt",encoding="utf-8",newline="") as f:
        yield from csv.DictReader(f)


def table(name):
    return csv_rows(TABLES/name)


def index(row):
    return row["scenario"],int(row["seed"])


def episode_csv(owner,name):
    m=read(owner/"complete.json")["artifacts_sha256"]
    path,digest=next((p,h) for p,h in m.items() if p.rsplit("/",1)[-1]==name)
    return csv_rows(verified(owner,path,digest))


def check_bridge(bridge,wanted):
    checked={}
    paths=((BENCHMARK,"episodes.csv","G","g_reward","reward"),(BINARY,"binary_episode_results.csv","Binary-Immediate","binary_reward","reward"),
           (ORACLES,"oracle_episode_results.csv","Oracle-Immediate","oracle_reward","native_reward"))
    for owner,name,policy,dst,src in paths:
        seen=set()
        for r in episode_csv(owner,name):
            if r["inventory"]!="60" or r["policy"]!=policy:
                continue
            key=index(r)
            require(key in wanted and key not in seen,"Independent source CSV has an unexpected or duplicate seed.")
            require(float(r[src])==float(bridge[key][dst]) and r["terminal_inventory"]=="0",
                    f"Archived source CSV and audit episode reward disagree for {key} {policy}.")
            seen.add(key)
        require(seen==wanted,f"Source archived {policy} coverage is incomplete.")
        checked[policy]=len(seen)
    require(set(bridge)==wanted,"Published ledger does not cover the complete 30,000 seed population.")
    for row in bridge.values():
        g,b,o=[float(row[k]) for k in ("g_reward","binary_reward","oracle_reward")]
        for a,k,i in ((b-g,"binary_minus_g","bg"),(b-o,"binary_minus_oracle","bo"),(o-g,"oracle_minus_g","og")):
            require(a==float(row[k]) and abs(a*60-int(row[i+"_native_ticks"]))<1e-10,"Archived float difference or native tick delta changed.")
        require(int(row["bg_native_ticks"])==int(row["bo_native_ticks"])+int(row["og_native_ticks"]),
                "Paired reward bridge failed independent integer read-back.")
    return checked


def check_reset(bridge,wanted):
    n=Counter()
    found={}
    for row in table("reset_seed_ledger.csv.gz"):
        key=index(row)
        require(row["inventory"]=="60" and key not in found,"Duplicate or invalid row in reset ledger.")
        p=float(row["p_buy"])
        pred="BUY" if p>=.5 else "SELL"
        kind="F" if pred=="BUY" else "A"
        oracle="F" if row["true_regime"]=="BUY" else "A"
        require(0<=p<=1 and row["predicted_regime"]==pred and row["binary_expert"]==kind and row["oracle_expert"]==oracle
                and row["reset_group"]==bridge[key]["reset_group"],"Independent Binary/Oracle reset mapping or group tie-out failed.")
        n[row["scenario"],row["true_regime"],pred]+=1
        found[key]=row
    require(set(found)==wanted,"Reset ledger did not exhaust the matched seeds.")
    checks=(("BUY","BUY","buy_as_buy"),("BUY","SELL","buy_as_sell"),("SELL","SELL","sell_as_sell"),("SELL","BUY","sell_as_buy"))
    for c in table("initial_regime_confusion.csv"):
        if c["inventory"]=="60":
            for a,b,f in checks:
                require(n[c["scenario"],a,b]==int(c[f]),"Published reset confusion differs from per-seed rows.")
    return found


def check_settlement(wanted,reset,bridge):
    found=set()
    term=set()
    totals=defaultdict(lambda:[0,0])
    for row in table("seed_settlement_windows.csv.gz"):
        label=row["window"]
        if label not in {"first settled boundary","termination"}:
            continue
        key=index(row)
        policy=row["policy"]
        ix=(*key,policy)
        if label=="termination":
            require(ix not in term and float(row["cumulative_native_reward"])==float(bridge[key][
                {"G":"g_reward","Binary-Immediate":"binary_reward","Oracle-Immediate":"oracle_reward"}[policy]]) and row["remaining_lots"]=="0",
                "Archived terminal reward or inventory did not read back.")
            term.add(ix)
            continue
        require(ix not in found and key in wanted and int(row["cumulative_sold_lots"])+int(row["remaining_lots"])==60,
                "First settled quantity does not conserve parent inventory or appears twice.")
        found.add(ix)
        q=int(row["window_filled_lots"])
        r=float(row["window_reward"])
        v=row["native_reference_relative_window_vwap"]
        require((q>0 and abs(r*60/q-float(v))<1e-12) or (q==0 and r==0 and not v),
                "First settled interval reference-relative price does not reconcile.")
        if policy=="Binary-Immediate":
            basis=reset[key]
            require(q==int(basis["binary_first_window_active_lots"])+int(basis["binary_first_window_passive_lots"]),
                    "First window fill accounting differs between ledgers.")
            if q:
                require(abs(float(v)-(float(basis["binary_first_window_actual_price"])-float(basis["binary_native_reference_bid"])))<1e-12,
                        "Independently checked Binary direct VWAP disagrees with reconstructed VWAP.")
        totals[key[0],policy][0]+=q
        totals[key[0],policy][1]+=1
    require(found==term=={(*key,p) for key in wanted for p in POLICIES},"A settled window or termination record is missing.")
    for m in table("first_5s_execution_comparison.csv"):
        if m["inventory"]=="60" and m["group"]=="All seeds":
            q,n=totals[m["scenario"],m["policy"]]
            require(int(m["seeds"])==n==10000 and q/n==float(m["mean_filled_lots"]),
                    "First-window mean sold lots does not reconcile with the settled ledger.")
    return len(found)


def check_divergence(wanted,reset,bridge):
    found=set()
    mechanisms=Counter()
    for r in table("first_divergence_by_seed.csv"):
        key=index(r)
        require(key in wanted and key not in found and r["reset_group"]==reset[key]["reset_group"],
                "First divergence key/group not unique or inconsistent.")
        found.add(key)
        mechanisms["before_error"]+=int(r["unexplained_execution_divergence_before_prediction_error"])
        mechanisms["same_initial_action"]+=int(r["exact_initial_action"])
        mechanisms["perfect_on_archive"]+=int(not r["first_binary_error_s"] and r["identical_complete_execution_on_archived_fields"]=="1")
        require(float(r["binary_minus_oracle"])==float(bridge[key]["binary_minus_oracle"]),"Divergence ledger reward differs.")
        expect_correct=r["reset_group"].endswith(" correct")
        error_at_reset=bool(r["first_binary_error_s"]) and float(r["first_binary_error_s"])==0.
        require(expect_correct!=error_at_reset,
                "Reset correctness does not align with first error clock.")
        if r["first_binary_error_s"] and r["first_expert_diff_s"]:
            mechanisms["same_error_and_expert_time"]+=int(float(r["first_binary_error_s"])==float(r["first_expert_diff_s"]))
    require(found==wanted,"Divergence ledger is missing a seed.")
    return dict(mechanisms)


def check_events(wanted):
    counts=Counter()
    for side,name in (("BUY→SELL","buy_to_sell_error_sequences.csv"),("SELL→BUY","sell_to_buy_error_sequences.csv")):
        seen=set()
        for e in table(name):
            key=index(e)
            rev=(*key,int(e["reversal_index"]))
            require(key in wanted and rev not in seen and e["direction"]==side,"Executed reversal row has bad identity.")
            seen.add(rev)
            stamp=int(e["effective_s"])
            times=[float(t) for t in e["pre_action_seconds"].split("|") if t]
            prob=[float(t) for t in e["p_buy_trace"].split("|") if t]
            n=len(times)
            require(n==len(prob)==int(e["observed_decisions"])
                    and all(stamp<t<=float(e["epoch_end_s"]) for t in times)
                    and int(e["false_decisions"])==sum((p>=.5)==(side=="BUY→SELL") for p in prob),
                    "Independent causal time or false decision calculation differs.")
            key2=(e["scenario"],side)
            counts[(*key2,"executed")]+=1
            counts[(*key2,"decisions")]+=n
            counts[(*key2,"observed")]+=int(n>0)
            counts[(*key2,"false_decisions")]+=int(e["false_decisions"])
    for r in table("sell_error_persistence.csv"):
        if r["inventory"]=="60":
            for metric in ("executed","observed","decisions","false_decisions"):
                require(counts[r["scenario"],r["reversal_direction"],metric]==int(r[metric]),
                        "Directional reversal totals differ from independent event rows.")
    return sum(v for k,v in counts.items() if k[-1]=="executed")


def check_report_outputs():
    analysis=read(ANALYSIS)
    require(analysis["status"]=="PASS" and analysis["new_native_rollouts"]==0,"Analysis pass is required.")
    for name,digest in analysis["table_hashes"].items():
        verified(OWNER,name,digest)
    figures=sorted((OWNER/"figures").glob("*.png"))
    require(len(figures)==6,"The six requested figures are missing.")
    for path in figures:
        with Image.open(path) as im:
            require(im.format=="PNG" and min(im.size)>600,f"Unreadable diagnostic figure: {path.name}.")
            im.verify()
    report=OWNER/"REPORT.md"
    text=report.read_text(encoding="utf-8")
    require("Q1." in text and "Q6." in text and "Causally identified?" in text and "Next research step" in text,
            "Final report is missing a required section.")
    return analysis


def check():
    roster=read(SEEDS)["evaluation"]
    wanted={(k.split("/")[1],seed) for k,v in roster.items() if k.startswith("60/") for seed in v}
    bridge={index(r):r for r in table("binary_oracle_g_reward_bridge.csv")}
    require(len(wanted)==30000,"Bad primary roster.")
    rewards=check_bridge(bridge,wanted)
    reset=check_reset(bridge,wanted)
    sample=check_settlement(wanted,reset,bridge)
    divergence=check_divergence(wanted,reset,bridge)
    events=check_events(wanted)
    a=check_report_outputs()
    require(all(k in a["per_cell"] for k in roster),"Secondary control cohorts are incomplete.")
    evidence=dict(status="PASS",primary_matched_seeds=len(wanted),episode_reward_csv_crosscheck=rewards,
           initial_prediction_rows=len(reset),policy_seed_5s_settlement_and_terminal_rows=sample,
           divergence_ledger=divergence,reversal_epochs_from_original_executed_events=events,
           table_count=len(a["table_hashes"]),decoded_figures=6,report_sha256=sha(OWNER/"REPORT.md"),checked_at=now())
    seal(DIAG/"independent_readback.json",evidence)
    print("[read-back] Verified 90,000 archived primary episode rewards, 30,000 seed-level outputs, figures and report.",flush=True)


if __name__=="__main__":
    require(sys.dont_write_bytecode and len(sys.argv)==1,"Run the independent reader with -B.")
    check()
