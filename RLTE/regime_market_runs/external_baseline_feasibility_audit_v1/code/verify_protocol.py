"""Verify archived benchmark joins and the frozen Logistic-Normal training reference."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import sys

from external_audit_io import EVIDENCE, RLTE, RUNS, STATIONARY, now, read, require, seal, sha, verified
from st_sources import FINAL, LOTS, MATCHES, REPRO, check_dynamic, receipt

STATIONARY_SHA = "17b7c7eb8b736b0be13b2d3255e57bb77e9cc7ef1e39dbdc26971ab7dbd941c5"
P = ("G", "F", "A", "Static-Old", "Hybrid-Temporal")
CURRENT_SOURCES = ("simulation/agents.py", "simulation/market_gym.py", "config/config.py",
                   "limit_order_book/limit_order_book.py", "rl_files/actor_critic.py", "rl_files/MOE.py",
                   "initial_shape/noise_flow_65.npz")
DYNAMIC_PLAN = {"S1": [75], "S4": [36, 111], "S5": [36, 75, 114]}


def json_load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def files_from_receipt(owner, doc, *paths):
    hashes = {p: doc["artifact_sha256"][p] for p in paths}
    for p, h in hashes.items():
        verified(owner, p, h)
    return hashes


def check_rows(path, roster, kind):
    """Verify exact keys, archived only, against the authorized cohort joins."""
    observed = set()
    counts = Counter()
    for row in rows(path):
        inv = int(row["inventory"]) if "inventory" in row else int(kind)
        scenario = row.get("scenario", "Stationary")
        policy = row["policy"]
        seed = int(row["seed"])
        key = (inv, scenario, policy)
        require(key in roster and seed in roster[key] and (key, seed) not in observed, f"Incorrect archive row identity at {path}.")
        counts[key] += 1
        observed.add((key, seed))
    require(counts == {k: len(v) for k, v in roster.items()}, f"An archived seed-policy join is incomplete at {path}.")
    return {"/".join(map(str,k)):n for k,n in sorted(counts.items())}


def ranges(first, last, block):
    return (first <= block["start"] + block["capacity"] - 1 and block["start"] <= last)


def analyze_training(lot, eval_ranges, frozen):
    root = RUNS / f"strategic{lot}_G400_seed0"
    cfg_file = root / "run_config.json"
    record = json_load(cfg_file)
    conf = record["config"]
    completion = json_load(root / "complete.json")
    block = f"strategic_lots_{lot}"
    stage = f"{block}/generalist"
    paths = (f"{block}/generalist_checkpoint.pt", f"{block}/generalist_final_checkpoint.pt", f"{stage}/selected.pt",
             f"{stage}/normalizer.pt", f"{stage}/stage_complete.json", f"{stage}/validation_curve.csv")
    pins = files_from_receipt(root, completion, *paths)
    published = (root/paths[0]).relative_to(RLTE).as_posix()
    matches = [m for m in frozen[f"strategic{lot}"]["experts"].values() if m["path"] == published]
    require(len(matches) == 1 and matches[0]["file_sha256"]==pins[paths[0]],
            "Frozen published G differs from this completed training owner.")
    arch = matches[0]
    stat = json_load(root / f"{stage}/stage_complete.json")
    seed_file = root / "seed_reservations.json"
    plan = json_load(seed_file)["seed_plan"]
    train, validation = (plan[k] for k in ("train_generalist","validation_generalist"))
    require(record["config_sha256"] == completion["config_sha256"] == stat["provenance"]["config_sha256"]
            and completion["training_complete"] and completion["episodes"] == stat["episodes"] == 512_000
            and completion["updates"] == conf["generalist_updates"] == 400 and conf["target_market"] == "strategic"
            and conf["drop_feature"] is None and conf["time_delta"] == 15 and conf["terminal_time"] == 150
            and conf["seed"] == 0 and conf["batch_trajectories"] == 1280 and conf["validation_episodes"] == 100,
            "G protocol totals changed.")
    require(all(not ranges(a,b,part) for a,b in eval_ranges for part in (train,validation)),
            "A Generalist training/selection reservation overlaps the requested benchmark seeds.")
    unique, directions = set(), Counter()
    n_steps = 0
    for i in range(1,401):
        rel = f"{stage}/direction_batches/{i:06d}.json"
        raw = (root / rel).read_bytes()
        require(hashlib.sha256(raw).hexdigest() == completion["artifact_sha256"][rel], "Direction ledger digest changed.")
        batch = json.loads(raw)
        require(batch["update"] == i and batch["forced_direction"] is None and len(batch["accepted"]) == 1280,
                "Generalist update no longer has 1,280 unforced trajectories.")
        for item in batch["accepted"]:
            seed = item["seed"]
            require(seed not in unique and item["direction"] in ("buy","sell") and item["complete_episode"],
                    "Duplicate or invalid Generalist training trajectory.")
            unique.add(seed)
            directions[item["direction"]] += 1
            n_steps += item["steps"]
    require(unique == set(range(train["start"], train["start"]+stat["episodes"])) and n_steps==stat["actual_steps"],
            "Generalist training seed or native step accounting does not reconcile.")
    curve = list(rows(root / f"{stage}/validation_curve.csv"))
    selected_update = completion["selected_update"]
    require([int(x["updates"]) for x in curve] == list(range(0,401,20))
            and all(x["scenario"]=="random" and x["evaluation_mode"]=="deterministic" and int(x["episodes"])==100 for x in curve),
            "Generalist validation cadence differs.")
    chosen = max(curve, key=lambda x:float(x["mean_reward"]))
    require(int(chosen["updates"])==selected_update, "Selected G update does not maximize the sealed validation curve.")
    keys = ("device", "workers", "num_envs", "trajectories_per_env", "batch_trajectories", "generalist_updates", "validate_every",
            "validation_episodes", "seed", "gamma", "return_estimator", "advantage_normalization", "advantage_std_unbiased",
            "actor_loss", "critic_loss_coefficient", "entropy_loss_coefficient", "optimizer_steps_per_network_per_update",
            "learning_rate", "adam_epsilon", "max_grad_norm", "generalist_exploration", "generalist_network_init", "architecture")
    cfg_unchanged = all(sha(RLTE / p)==h for p,h in conf["source_sha256"].items()
                        if p in CURRENT_SOURCES)
    require(cfg_unchanged, "An original Generalist training input differs from current source.")
    return dict(inventory=lot, path=root.relative_to(RLTE).as_posix(), selected_checkpoint=arch,
                training_environment="native unforced Stationary Strategic", direction_counts=dict(directions),
                native_training_episodes=stat["episodes"], native_training_decisions=n_steps,
                observed_training_seeds=[min(unique),max(unique)], seed_reservations={"training":train,"selection":validation},
                requested_benchmark_ranges_disjoint=True, selected_update=selected_update,
                selected_validation_reward=chosen, validation_checks=len(curve), config=dict((k,conf[k]) for k in keys),
                runtime_versions=record["runtime"]["versions"], training_git_commit=record["runtime"]["git_commit"],
                files={**pins, "run_config.json":sha(cfg_file),"complete.json":sha(root/"complete.json"),
                       "seed_reservations.json":sha(seed_file)}, matching_training_native_sources=cfg_unchanged)


def main():
    rebased = check_dynamic()
    dynamic = receipt(FINAL)
    scoped_names = ("manifests/configuration_manifest.json", "manifests/seed_manifest.json", "protocol.json",
                    "episodes/native_episode_summary.csv", "manifests/frozen_model_identity.json", "manifests/integrity_audit.json")
    dyn_hashes = files_from_receipt(FINAL, dynamic, *scoped_names)
    cfg = read(FINAL / "manifests/configuration_manifest.json")
    seeds = read(FINAL / "manifests/seed_manifest.json")
    spec = read(FINAL / "protocol.json")
    med = cfg["native_pressure"]
    require(cfg["side"]=="SELL" and cfg["horizon_s"]==150 and cfg["warmup_s"]==15 and cfg["expert_execution_s"]==15
            and (med["strategic_market_lots"],med["strategic_limit_lots"],med["strategic_cadence_s"])==(1,2,3)
            and med["strategic_forced_direction"] is None and dynamic["main_episodes"]==300_000
            and all(cfg["cells"][f"{l}/{s}"]["schedule"]==schedule for l in LOTS for s,schedule in DYNAMIC_PLAN.items()),
            "The sealed Dynamic benchmark protocol differs from the requested reference.")
    dyn = seeds["seed_blocks"]["evaluation"]["seeds"]
    require(len(dyn)==len(set(dyn))==MATCHES and seeds["shared_across_inventories"] and seeds["shared_across_scenarios"]
            and seeds["shared_across_policies"], "Dynamic seed pairing differs.")
    dyn_set = set(dyn)
    dyn_rows = check_rows(FINAL/"episodes/native_episode_summary.csv",
                         {(l,s,p):dyn_set for l in LOTS for s in DYNAMIC_PLAN for p in spec["policies"]},"Dynamic")
    station = read(verified(STATIONARY,"complete.json",STATIONARY_SHA))
    require(station["status"]=="complete" and station["main_episodes"]==20_000, "Reference Stationary DualClock run incomplete.")
    stationary_hashes = files_from_receipt(STATIONARY,station,"manifests/configuration_manifest.json",
                                            "manifests/seed_manifest.json","episodes/native_episode_summary.csv")
    stat_cfg = read(STATIONARY/"manifests/configuration_manifest.json")
    require(stat_cfg["market_pressure"]==med and stat_cfg["reversals"]==[]
            and stat_cfg["side"]=="SELL" and stat_cfg["execution_clock_s"]==15,
            "Sealed Stationary market pressure or clock differs from the verified reference.")
    require(stat_cfg["horizon_s"]==150 and stat_cfg["warmup_s"]==15 and stat_cfg["maximum_model_execution_decisions"]==10,
            "Original Stationary time base differs.")
    stationary_seeds = read(STATIONARY/"manifests/seed_manifest.json")["cohorts"]
    result = {}
    ranges_eval = [(min(dyn),max(dyn))]
    for l in LOTS:
        root = REPRO[l]
        source = receipt(root)
        pin = files_from_receipt(root,source,"seed_manifest.json","config.json","episodes.csv")
        reference = read(root/"config.json")["market"]
        original = read(root/"seed_manifest.json")["seeds"]
        require(source["verdict"]=="EXACT PASS" and source["native_episodes"]==50_000
                and reference["market"]=="strategic" and reference["execution_direction"]=="sell"
                and reference["time_delta"]==15 and reference["terminal_time"]==150 and reference["forced_direction"] is None
                and reference["drop_feature"] is None and reference["num_lots"]==l and reference["observation_dim"]==27+2*l
                and reference["action_dim"]==7 and len(original)==len(set(original))==MATCHES
                and original == stationary_seeds[str(l)]["seeds"], "Original Stationary pairing or protocol changed.")
        roster = set(original)
        keys = check_rows(root/"episodes.csv",{(l,"Stationary",f"{p}{l}"):roster for p in P},str(l))
        ranges_eval.append((min(roster),max(roster)))
        result[str(l)] = dict(owner=root.name, config=reference, seeds=[min(roster),max(roster)],
                               unique_seeds=len(roster), archived_rows=keys, seed_authority=pin["seed_manifest.json"],
                               artifacts=pin, receipt_sha256=sha(root/"complete.json"))
    stat_rows = check_rows(STATIONARY/"episodes/native_episode_summary.csv",
          {(l,"Stationary","DualClock MoE"):set(stationary_seeds[str(l)]["seeds"]) for l in LOTS},"Stationary")
    frozen = read(FINAL/"manifests/frozen_model_identity.json")["frozen_source_identity"]["original"]
    with ThreadPoolExecutor(max_workers=2) as executor:
        training = list(executor.map(lambda l: analyze_training(l,ranges_eval,frozen), LOTS))
    seal(EVIDENCE/"reference_protocol.json", dict(status="PASS", pressure=med, evaluation_clock_s=15, warmup_s=15,
          horizon_s=150, execution="SELL", static=stat_cfg, dynamic=cfg, stationary_original=result,
          stationary_dualclock=dict(owner=STATIONARY.name, receipt_sha256=STATIONARY_SHA,
                                    exact_seed_joins=stat_rows, artifacts=stationary_hashes),
          dynamic_300k=dict(owner=FINAL.name, evaluated_unique_seed_ids=len(dyn), seeds=[min(dyn),max(dyn)],
                            scenarios=DYNAMIC_PLAN, exact_seed_joins=dyn_rows, artifacts=dyn_hashes,
                            controls=list(spec["policies"]), receipt_sha256=rebased["final_receipt_sha256"]),
          sealed_local_model_training=training, baseline_evaluation_episodes_per_policy=80_000,
          four_baseline_evaluation_episodes=320_000, checked_at=now()))
    for g in training:
        print("[training reference]",g["inventory"],g["direction_counts"],g["native_training_decisions"],
              g["selected_update"],g["selected_validation_reward"]["mean_reward"],flush=True)
    print("[protocol] verified two Stationary and six Dynamic cells, exact archival joins and original G selection",flush=True)


if __name__ == "__main__":
    require(sys.dont_write_bytecode,"Use Python -B for the archive-only protocol audit.")
    main()
