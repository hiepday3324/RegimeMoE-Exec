
"""Independently check the published audit ledgers, report, and sealed receipt."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import gzip
import sys

from fidelity_io import BENCHMARK, DIAG, OWNER, TABLES, now, read, require, seal, sha, verified_path

GROUP = {
    ("BUY", "F"): "correct specialist",
    ("SELL", "A"): "correct specialist",
    ("SELL", "F"): "wrong specialist",
    ("BUY", "A"): "wrong specialist",
    ("BUY", "G"): "G active",
    ("SELL", "G"): "G active",
}


def ledger(name):
    with gzip.open(TABLES / (name + ".csv.gz"), "rt", encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def content_checks():
    receipt = read(DIAG / "analysis_receipt.json")
    require(receipt["status"] == "PASS", "Benchmark provenance mismatch.")
    verified_path(BENCHMARK, "complete.json", receipt["source_complete_sha256"])
    descriptors = [*receipt["tables"].values(), *receipt["ledgers"].values()]
    with ThreadPoolExecutor(max_workers=8) as pool:
        for _ in pool.map(lambda x: verified_path(OWNER, x["path"], x["sha256"]), descriptors):
            pass
    totals = Counter()
    paths = {}
    for row in ledger("hybrid5s_decision_ledger"):
        inv, scenario, seed = (row[key] for key in ("inventory","scenario","seed"))
        key = inv, scenario, seed
        seen, previous, n_correct, n_wrong, n_g, perfect_b, completed = paths.get(key, (0,None,0,0,0,True,False))
        truth, active = row["visible_true_regime"], row["active_expert"]
        time = int(row["pre_action_observation_seconds"])
        history = row["executed_reversal_history_strictly_before_observation"].split("/")
        p_buy = float(row["p_buy"])
        nominee = "A" if p_buy <= .2 else ("F" if p_buy >= .6 else "G")
        label = GROUP[truth,active]
        binary_right = (p_buy >= .5) == (truth == "BUY")
        require(time == 5 * seen and int(row["decision_index"]) == seen and not completed
                and row["activation"] == label and row["nomination"] == nominee
                and all(not t or int(t) < time for t in history)
                and (row["previous_active_expert"] or None) == previous
                and bool(int(row["confirmed_switch"])) == (seen > 0 and previous != active)
                and bool(int(row["binary_direction_correct"])) == binary_right,
                f"Independent decision cross-check failed at {key}/{time}.")
        totals[(inv,scenario,label)] += 1
        paths[key] = (seen+1,active,n_correct+(label=="correct specialist"),n_wrong+(label=="wrong specialist"),
                      n_g+(label=="G active"),perfect_b and binary_right, bool(int(row["terminal_after_interval"])))
    node = Counter()
    episode_rows = 0
    for row in ledger("episode_fidelity_ledger"):
        episode_rows += 1
        if row["policy"] != "Hybrid-5s":
            continue
        inv, scenario, seed = (row[key] for key in ("inventory","scenario","seed"))
        n, _, c, w, g, b, terminal = paths.pop((inv,scenario,seed))
        require(terminal and [n,c,w,g,int(b),int(n==c)] == [int(row[k]) for k in (
            "observed_decisions","correct_specialist_decisions","wrong_specialist_decisions","g_decisions",
            "perfect_binary_at_all_observations","perfect_specialist_at_all_decisions")],
            f"Episode count and decision ledger differ for {inv}/{scenario}/{seed}.")
        times = [float(row[k]) for k in ("correct_specialist_seconds","wrong_specialist_seconds","generalist_seconds")]
        require(abs(sum(times)-float(row["elapsed_episode_seconds"])) < 1e-9,"Episode time is not conserved.")
        node[inv,scenario] += 1
    reversal_counts = Counter((row["inventory"],row["scenario"],row["policy"])
                              for row in ledger("executed_reversal_ledger"))
    require(not paths and len(node) == 6 and set(node.values()) == {10000} and episode_rows == 120000
            and sum(totals.values()) == receipt["hybrid5s_decisions"]
            and sum(reversal_counts.values()) == receipt["ledgers"]["executed_reversal_ledger.csv.gz"]["rows"],
            "An independent ledger count does not match the published aggregation.")
    with (TABLES / "routing_fidelity_by_condition.csv").open(encoding="utf-8", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["phase"]=="ALL" and row["policy"]=="Hybrid-5s"]
    require(len(rows)==6,"Incomplete primary activation table.")
    for row in rows:
        key = row["inventory"],row["scenario"]
        for label, field in (
                ("correct specialist","correct_specialist_decisions"),("wrong specialist","wrong_specialist_decisions"),("G active","g_decisions")):
            require(int(row[field])==totals[(*key,label)],"Aggregate activation total differs from the decision audit.")
        require(reversal_counts[(*key,"Hybrid-5s")]==receipt["conditions"]["/".join(key)]["analysed_hybrids"]["Hybrid-5s"]["executed_reversals"],
                "Aggregate reversal total differs from the reversal ledger.")
    result = dict(status="PASS",verification="independent stdlib read-back of every derived ledger row and output SHA-256",
                  hybrid5s_episodes=sum(node.values()),hybrid5s_decisions=sum(totals.values()),episodes_in_comparison_ledger=episode_rows,
                  executed_reversal_rows=sum(reversal_counts.values()),checksummed_tables_and_ledgers=len(descriptors),
                  verified_at=now())
    seal(DIAG / "independent_verification.json",result)
    print(f"[verification] {result['hybrid5s_decisions']:,} independently checked decisions, {len(descriptors)} artifact checksums match")


def final_checks():
    receipt = read(OWNER / "complete.json")
    require(receipt["status"]=="complete" and receipt["new_native_rollouts"]==0,"Invalid audit completion.")
    for relative, expected in receipt["artifacts_sha256"].items():
        verified_path(OWNER,relative,expected)
    files={p.relative_to(OWNER).as_posix() for p in OWNER.rglob("*") if p.is_file() and p!=OWNER/"complete.json"}
    require(files==set(receipt["artifacts_sha256"]),
            "The completion receipt and isolated output contents differ.")
    require(receipt["source_benchmark_receipt_sha256"]==sha(BENCHMARK/"complete.json")
            and read(DIAG/"independent_verification.json")["status"]=="PASS"
            and (OWNER/"REPORT.md").stat().st_size>512,"Incomplete evidence for the recorded completion.")
    print(f"[verification] sealed report and all {len(files)} audit artifacts verified")


if __name__ == "__main__":
    require(sys.dont_write_bytecode and len(sys.argv)==2 and sys.argv[1] in ("ledgers","complete"),
            "Use python -B verify_fidelity.py ledgers|complete.")
    (content_checks if sys.argv[1]=="ledgers" else final_checks)()
