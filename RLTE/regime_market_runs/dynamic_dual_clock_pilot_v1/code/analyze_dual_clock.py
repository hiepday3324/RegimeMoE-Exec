"""Independent replay and reconciliation of the sealed native tape, then statistics."""
from collections import Counter
from itertools import groupby
import csv
import sys

import numpy as np

from dc_io import ANALYSIS, BOOTSTRAPS, DIAG, LOTS, MATCHES, MODELS, NATIVE_COMPLETE, OWNER, POLICIES, PROTOCOL, STATS, TOTAL
from dc_io import now,read,require,seal,sha
from dc_models import guard,load_frozen
from dc_statistics import Bootstrap,estimate
from dc_store import ARRAYS,MatchedReset,entries,load,table
from dc_recognition import replay_cell
from reward10k_protocol import hash_value

EQUIV=DIAG/"inference_frequency_equivalence.json"


def csv_rows(path):
    with path.open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))


def join(data):
    offset=offset_d=0
    bodies={k:[] for k in ARRAYS}
    for d in data:
        for k,x in d.items():
            if x.dtype.names and "episode" in x.dtype.names:
                x=x.copy()
                x["episode"]+=offset
            elif k=="episodes":
                x=x.copy()
                x["first_decision"]+=offset_d
            bodies[k].append(x)
        offset+=len(d["episodes"])
        offset_d+=len(d["decisions"])
    out={k:np.concatenate(v) for k,v in bodies.items()}
    require(len(out["episodes"])==MATCHES*len(POLICIES),"Cell join changed the number of native episodes.")
    return out


def main():
    require(sys.dont_write_bytecode and not ANALYSIS.exists(),"Use Python -B on this new open analysis.")
    native=read(NATIVE_COMPLETE)
    require(native["main_episodes"]==TOTAL and native["failed_or_missing_main_rollouts"]==0
            and native["protocol_sha256"]==sha(PROTOCOL),"Incomplete or changed pilot execution.")
    experts,classifiers,ids=load_frozen()
    require(hash_value(ids)==hash_value(read(MODELS)),"Frozen classifier identities differ from the sealed pilot.")
    cross=MatchedReset()
    boot=Bootstrap(MATCHES)
    e,q={},{}
    samples=[]
    all_diagnostics={n:[] for n in ("temporal","boundaries","offline","offline_summary","events","delays_summary")}
    proof=Counter()
    valid={}
    evidence=Counter()
    for (lot,sc),group in groupby(entries(),key=lambda a:(a[0]["inventory"],a[0]["scenario"])):
        loaded=[]
        for head,path in group:
            name=path.relative_to(OWNER).as_posix()
            digest=sha(path)
            require(native["partitions_sha256"][name]==digest,"A native tape changed between execution and analysis.")
            valid[name]=digest
            d=load(path,head)
            cross.update(head,d)
            loaded.append(d)
            ep=d["episodes"]
            # Index every replayable native episode in its original partition.
            for j,row in enumerate(ep):
                samples.append(dict(inventory=lot,scenario=sc,policy=POLICIES[row["policy"]],seed=int(row["seed"]),
                    initial_regime="BUY" if row["initial_buy"] else "SELL",native_reward=row["reward"],completion_s=row["completion_seconds"],
                    executed_lots=lot,observed_decisions=int(row["decisions"]),actual_reversals=int(row["executed_reversals"]),
                    terminal_liquidation=bool(row["native_terminal_liquidation"]),passive_share=row["passive_fill_share"],
                    native_fill_reference_bid=d["reference_bid"][j],archive=name,archive_row=j))
        native_cell=join(loaded)
        rec=native_cell["episodes"]
        p=native_cell["fills"]
        trade=np.bincount(p["episode"],weights=p["lots"],minlength=len(rec)).astype(int)
        e[lot,sc]=rec.reshape(MATCHES,len(POLICIES))
        q[lot,sc]=trade.reshape(MATCHES,len(POLICIES))
        require((trade==lot).all(),"Matched outcomes fail price/volume reconciliation.")
        for fields in ("decisions","router","events","fills","order_requests","execution_calls"):
            proof[fields]+=len(native_cell[fields])
        result=replay_cell(lot,sc,native_cell,classifiers,boot,experts)
        for k in all_diagnostics:
            all_diagnostics[k].extend(result[k])
        evidence.update(result["evidence"])
        print(f"[analysis] Strategic{lot}/{sc} | native economics and offline classifier replays verified",flush=True)
    require(valid==native["partitions_sha256"] and len(samples)==TOTAL and len(cross.physical)==MATCHES
        and len(cross.inventory)==len(LOTS)*MATCHES and evidence["reset_parities"]==3*6*MATCHES,
        "Analysis artifacts do not cover the entire main matrix.")
    require(evidence["boundary_only_temporal_scores"]==evidence["dual_boundaries_same_nomination_and_action"]==
            len(all_diagnostics["offline"]) and evidence["continuous_later_router_scores"]==
            evidence["boundary_only_temporal_scores"]+evidence["saved_intermediate_inference_calls"]
            and evidence["online_probability_replays"]==proof["router"],"Incomplete stateless inference proof.")
    final=guard(experts,classifiers,ids)
    require(final==native["final_frozen_guard"],"Frozen tensor state differs from the fully executed native experiment.")
    m=estimate(e,q,boot)
    paths={"temporal":"temporal_recognition.csv","boundaries":"execution_boundary_accuracy.csv",
           "offline":"matched_boundary_nominations.csv","offline_summary":"matched_boundary_recognition_comparison.csv",
           "events":"executed_reversal_adaptation_records.csv","delays_summary":"adaptation_timing.csv"}
    for key,name in paths.items():
        table(STATS/name,all_diagnostics[key])
    table(OWNER/"episodes/native_episode_summary.csv",samples)
    seal(EQUIV,dict(status="PASS",**evidence,frozen_models_sha256=sha(MODELS),
        same_boundary_predictions=True,same_binary_nomination=True,same_deterministic_expert_action=True,
        common_state_comparison="Temporal15 and Temporal5 scored on the same saved DualClock 15s execution states and actual pre-action labels.",
        exact_countercheck="Two independent episode-local 5s histories, one scoring every tick and one scoring only at native boundaries. All boundary scores and CUDA actions match bit for bit.",
        causal_limit="Model parameters and input windows differ. Intermediate scores themselves add no information once the same history is kept.",
        verified_at=now()))
    sigma={p.relative_to(OWNER).as_posix():sha(p) for p in sorted(STATS.glob("*"))}
    for path in (OWNER/"episodes/native_episode_summary.csv",EQUIV):
        sigma[path.relative_to(OWNER).as_posix()]=sha(path)
    seal(ANALYSIS,dict(status="PASS",main_episodes=TOTAL,**dict(proof),bootstraps=BOOTSTRAPS,primary_comparisons=m,
            native_receipt_sha256=sha(NATIVE_COMPLETE),outputs_sha256=sigma,verified_at=now()))
    print(f"[analysis] {TOTAL:,} native episodes, {m} matched primary contrasts, {evidence['boundary_only_temporal_scores']:,} exact boundary-only action replays",flush=True)


if __name__=="__main__":
    main()

