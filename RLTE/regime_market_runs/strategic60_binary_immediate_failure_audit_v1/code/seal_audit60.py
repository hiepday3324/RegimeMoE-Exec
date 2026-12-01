
"""Publish and verify the audit receipt only after all independent checks pass."""
import sys

from audit60_io import (ANALYSIS, BENCHMARK, BINARY, DIAG, FIDELITY, LOSS, MANIFESTS, ORACLES, OWNER, PROTOCOL, SEEDS,
                        now, read, require, seal, sha, verified)


def signed(path):
    r=read(path)
    require(r.get("status")=="PASS",f"{path.name} did not pass.")
    return r


def publish():
    path=OWNER/"complete.json"
    require(not path.exists(),"Completion receipt already exists.")
    a=signed(ANALYSIS)
    independently=signed(DIAG/"independent_readback.json")
    protected=signed(MANIFESTS/"scientific_after.json")
    git=signed(MANIFESTS/"git_provenance_after.json")
    sources=signed(MANIFESTS/"audit_inputs.json")
    require(protected["baseline_sha256"]==sha(MANIFESTS/"scientific_before.json")
            and protected["files"]==len(read(MANIFESTS/"scientific_before.json")["files"])
            and not any(v for fields in protected["changes"].values() for v in fields.values()),
            "Pre-existing scientific preservation did not reconcile.")
    require(git["baseline_sha256"]==sha(MANIFESTS/"git_before.json"),"Scoped Git provenance did not reconcile.")
    require(a["per_cell"].keys()==read(SEEDS)["evaluation"].keys()
            and all(a["per_cell"][c]["seed_count"]==a["per_cell"][c]["exact_paired_bridge_rows"]==10000 for c in a["per_cell"])
            and a["archived_native_episodes"]==180000 and independently["primary_matched_seeds"]==a["primary_matched_seeds"]==30000
            and independently["episode_reward_csv_crosscheck"]=={"G":30000,"Binary-Immediate":30000,"Oracle-Immediate":30000}
            and independently["report_sha256"]==sha(OWNER/"REPORT.md") and a["protocol_sha256"]==sha(PROTOCOL)
            and a["seed_manifest_sha256"]==sha(SEEDS) and a["new_native_rollouts"]==0,
            "Population, source, report or archived-only protocol failed final verification.")
    source_inputs={p.name:sha(p/"complete.json") for p in (BENCHMARK,BINARY,ORACLES,FIDELITY,LOSS)}
    require(source_inputs[BINARY.name]==sources["binary_sha256"] and source_inputs[BENCHMARK.name]==sources["original_benchmark_sha256"]
            and source_inputs[ORACLES.name]==sources["oracle_sha256"],"A source experiment receipt changed.")
    artifacts={}
    for relative in ("code","manifests","tables","diagnostics","figures"):
        for file in sorted((OWNER/relative).iterdir()):
            require(file.is_file() and not file.is_symlink(),f"Unexpected partial output or alias in {relative}.")
            artifacts[file.relative_to(OWNER).as_posix()]=sha(file)
    artifacts["REPORT.md"]=sha(OWNER/"REPORT.md")
    record=dict(status="complete",study="Strategic60 Binary-Immediate failure diagnosis",completed_at=now(),
        native_rollouts=0,training_fits=0,primary_end_to_end_matched_seeds=30000,secondary_control_matched_seeds=30000,
        native_episodes_read=180000,primary_episode_reward_rows_verified_independently=90000,
        diagnostic_tables_verified=independently["table_count"],figures_verified=independently["decoded_figures"],
        protected_scientific_files_sha256_unchanged=protected["files"],git_provenance_status=git["status"],
        global_seed_history=sources["global_history"],input_receipts_sha256=source_inputs,artifacts_sha256=artifacts,
        available_comparative_fill_resolution="settled interval quantities and native bid-relative VWAP; exact fill legs for Binary only",
        inference_scope="matched archived policy effects and conditional descriptions; no new counterfactuals")
    seal(path,record)
    fresh=read(path)
    require(fresh["status"]=="complete" and fresh["artifacts_sha256"]==artifacts,"Completion receipt did not verify on read-back.")
    for name,digest in fresh["artifacts_sha256"].items():
        verified(OWNER,name,digest)
    print(f"[complete] {len(artifacts)} sealed outputs independently hashed. Receipt SHA-256 {sha(path)}",flush=True)


if __name__=="__main__":
    require(sys.dont_write_bytecode,"Use -B to protect the workspace.")
    publish()
