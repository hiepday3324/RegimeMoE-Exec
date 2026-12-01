
"""Recompute headline AUCs and audit all referenced reset-label populations from sealed archives."""
from collections import defaultdict
import gzip
import hashlib
import json
import subprocess

import numpy as np

from audit_reset_io import AUDIT60, BENCHMARK, CLASS60, DIAG, MANIFESTS, PHASE4A, ROOT, RUNS, TABLES, TRAINING, require, seal, sha, verified
from reset_static_models import artifact, check_receipt, classify, csv_rows, csv_write, features, load_models, metrics

EMITTED={}
POPULATIONS={}
CAL=[]


def add(lots, cohort, endpoint, clock, model, seeds, y, p, source, **notes):
    require(len(seeds)==len(set(seeds)) and len(seeds)==len(y),"AUC denominator contains duplicates or unmatched observations.")
    score,bins=metrics(y,p)
    record=dict(inventory=lots,cohort=cohort,clock_seconds=clock,native_time=0,episode_relative_time=0,
                endpoint=endpoint,model=model.name,positive_class="BUY",classifier_sha256=model.classifier,
                normalizer_sha256=model.normalizer,root_seed_min=int(min(seeds)),root_seed_max=int(max(seeds)),
                source=source,**score,**notes)
    CAL.extend(dict(cohort=cohort,inventory=lots,clock_seconds=clock,model=model.name,
               n=score["n"],**row) for row in bins)
    EMITTED[lots,cohort,model.name]=record
    prior=POPULATIONS.setdefault((lots,cohort),dict(zip(map(int,seeds),map(bool,y),strict=True)))
    require(prior==dict(zip(map(int,seeds),map(bool,y),strict=True)),"Comparison cohorts differ by model.")
    return record


def confirm(m,r):
    require(abs(m["auc"]-r.get("roc_auc",r.get("auc")))<2e-15 and abs(m["brier"]-r["brier"])<2e-15,
            f"Independent AUC/Brier differ in {m['cohort']} with {m['model']}: {m['auc']}, {m['brier']}.")
    return True


def historical(lots, models):
    owner=PHASE4A if lots==20 else CLASS60
    m=models[lots,"Static-Old"]
    stored=artifact(owner/"classifier_metrics.json")
    groups=defaultdict(list)
    for row in csv_rows(owner/"classification_predictions.csv"):
        label=row["native_direction"]
        require(label in ("buy","sell") and int(row["y"])==int(label=="buy"),"Original label direction is inverted or ambiguous.")
        groups[row["population"]].append(row)
    for cohort,rr in groups.items():
        source_clock=15
        pkey="logistic_3_p_BUY" if lots==20 else "probability_buy"
        y=[r["native_direction"]=="buy" for r in rr]
        p=np.asarray([float(r[pkey]) for r in rr])
        x=np.asarray([[float(r[k]) for k in ("raw_MOF","raw_short_drift","raw_cumulative_change")]
                      if lots==20 else json.loads(r["raw"]) for r in rr],np.float32)
        z=np.asarray([[float(r[k]) for k in ("z_MOF","z_short_drift","z_cumulative_change")]
                      if lots==20 else json.loads(r["normalized"]) for r in rr],np.float32)
        require((x[:,2]==0).all() and (lots!=20 or all(float(r["initial_time"])==0 for r in rr)),"Original metric did not use reset.")
        calc,_,scores=m.predict(x)
        require(np.array_equal(calc,z),"Historical marker and original saved normalization differ.")
        is_oof=cohort=="development_oof"
        if not is_oof:
            require(np.max(abs(scores-p))<2e-15,"Secondary saved predictions differ from final frozen checkpoint.")
        else:
            prefixes = "cross_validation_membership.json"
            membership=artifact(owner/prefixes)
            require(bool(membership) and len(rr)==256,"OOF population differs.")
        name=f"Stationary 15s original {cohort}"
        r=add(lots,name,"first observation before any execution action",source_clock,m,[int(x["seed"]) for x in rr],
              y,p,f"{owner.name}/classification_predictions.csv",probability_identity="five cross-validation held-out fold models" if is_oof else "final development-fitted frozen model",
              final_model_point_score_verified=not is_oof,model_role="development only OOF" if is_oof else "secondary diagnostic")
        if is_oof:
            r["classifier_sha256"]=sha(owner/"cross_validation_membership.json")
        published=stored[cohort]["logistic_3"]["point"] if lots==20 else stored[cohort]["binary"]
        r["published_metric_reproduced"]=confirm(r,published)


def frozen_test(lots, models):
    files=[f"data/strategic{lots}/test.npz",f"evaluation/test_predictions_{lots}.npz","manifests/seed_manifest.json",
           "evaluation/classification_metrics.json"]
    check_receipt(TRAINING,files)
    manifests=artifact(TRAINING/files[2])["seed_blocks"]
    with np.load(TRAINING/files[0],allow_pickle=False) as d, np.load(TRAINING/files[1],allow_pickle=False) as q:
        require(all(np.array_equal(d[k],q[k]) for k in ("seed","episode_id","decision_index","observation_hash")),
                "Held-out prediction rows are not aligned by episode, decision and hash.")
        zero=(d["decision_index"]==0)
        mask=zero&(d["policy_source"]=="G")
        seeds=d["seed"][mask]
        y=(d["current_true_regime_label"][mask]=="buy")
        require(set(seeds)==set(manifests[f"{lots}/TEST"]["seeds"]) and len(seeds)==224 and zero.sum()==672
                and (d["native_time"][zero]==0).all() and (d["actual_observation_time"][zero]==0).all()
                and np.array_equal(d["current_true_regime_label"][zero],d["initial_regime_label"][zero])
                and set(d["current_true_regime_label"][zero])=={"buy","sell"},
                "Held-out first-row seed, class, timing or policy multiplicity differs.")
        order=np.argsort(d["seed"][zero],kind="stable")
        o=d["observation"][zero][order].reshape(224,3,-1)
        require(np.array_equal(o[:,0].view(np.uint32),o[:,1].view(np.uint32))
                and np.array_equal(o[:,0].view(np.uint32),o[:,2].view(np.uint32)),
                "Native held-out reset differs by frozen source expert.")
        x=features(d["observation"][mask])
        require(np.array_equal(x,d["static_features"][mask]),"Wrong frozen held-out preprocessing.")
        history=artifact(TRAINING/files[3])[str(lots)]["static"]["all"]
        for name,archive in (("Static-Old","Static-15s"),("Static-5s","Static-5s")):
            model=models[lots,name]
            p=q[f"buy_probability_{archive}"][mask]
            z,score,replay=model.predict(x)
            require(np.max(np.abs(replay-p))<2e-15 and np.array_equal(q[f"active_expert_Hybrid-{archive.removeprefix('Static-')}"][mask],classify(p)),
                    "Held-out probability or t=0 ternary routing is inconsistent.")
            row=add(lots,"Independent 5s classifier TEST","first pre-action observation; one matched G reset per TEST seed",
                    5,model,seeds,y,p,f"{TRAINING.name}/{files[1]}",uses_fitted_checkpoint_as_serialized=True,
                    stationary_seeds=int((d["scenario"][mask]=="stationary").sum()))
            row["published_metric_reproduced"]=confirm(row,history["models"][archive])


def reproduction(lots, models):
    owner=RUNS/f"strategic{lots}_10k_reproduction_postmigration_v1"
    receipt=check_receipt(owner,["config.json","steps.csv","episodes.csv","seed_manifest.json","comparison.json"])
    require(receipt["status"]=="complete" and receipt["native_episodes"]==50000 and receipt["verdict"]=="EXACT PASS",
            "Stationary reproduction was not sealed exact.")
    config=artifact(owner/"config.json")
    require(config["market"]["time_delta"]==15 and config["market"]["forced_direction"] is None,"Reproduction clock changed.")
    pkey=f"Static-Old{lots}"
    atreset={}
    seeds=artifact(owner/"seed_manifest.json")["seeds"]
    for r in csv_rows(owner/"episodes.csv"):
        if r["policy"]==pkey:
            seed=int(r["seed"])
            require(seed not in atreset and r["native_direction"] in ("buy","sell"),"Duplicate stationary seed or malformed label.")
            atreset[seed]=(r["native_direction"],float(r["initial_probability_buy"]),r["initial_expert"])
    require(set(atreset)==set(seeds) and len(atreset)==10000,"Stationary model reset seed coverage changed.")
    rows={}
    for r in csv_rows(owner/"steps.csv"):
        if r["policy"]==pkey and float(r["timestep"])==0:
            seed=int(r["seed"])
            require(seed not in rows and r["native_direction"]==atreset[seed][0] and float(r["time_before"])==0
                    and float(r["inventory_before"])==lots and float(r["routing_probability_buy"])==atreset[seed][1]
                    and r["selected_expert"]==atreset[seed][2] and len(r["observation_before_sha256"])==64,
                    "Stationary first decision and episode metadata differ.")
            rows[seed]=True
    require(rows.keys()==atreset.keys(),"Stationary reset step coverage changed.")
    m=models[lots,"Static-Old"]
    add(lots,"Stationary 15s sealed 10K reproduction","initial Static-Old episode choice crosschecked against step 0",15,m,seeds,
        [atreset[s][0]=="buy" for s in seeds],[atreset[s][1] for s in seeds],f"{owner.name}/episodes.csv",
        uses_fitted_checkpoint_as_serialized=True,published_execution_verdict=receipt["verdict"])


def original_5s(models):
    receipt=artifact(BENCHMARK/"complete.json")
    sha_map=receipt["native_shards_sha256"]
    name=next(k for k in receipt["artifacts_sha256"] if k.endswith("/classification_diagnostics.json"))
    check_receipt(BENCHMARK,[name,"manifests/seed_manifest.json","input_identity.json","protocol.json"])
    published=artifact(BENCHMARK/name)["results"]
    require(receipt["native_episodes"]==420000 and receipt["status"]=="complete" and len(sha_map)==942,
            "Frozen Dynamic 5s benchmark seal differs.")
    roster=artifact(BENCHMARK/"manifests/seed_manifest.json")["seed_blocks"]
    paths={k:(i,"Old" if i==4 else "New") for k,i in (("Static-Old",4),("Static-5s",6))}
    binary_file="tables/reset_seed_ledger.csv.gz"
    check_receipt(AUDIT60,[binary_file,"tables/initial_regime_confusion.csv","manifests/source_seed_manifest.json"])
    with gzip.open(AUDIT60/binary_file,"rt",encoding="utf-8",newline="") as f:
        import csv
        binary={}
        for r in csv.DictReader(f):
            key=(r["scenario"],int(r["seed"]))
            require(key not in binary,"Duplicate Binary-Immediate audit seed.")
            binary[key]=(r["true_regime"]=="BUY",float(r["p_buy"]))
    require(len(binary)==30000,"Binary-Immediate reset archive incomplete.")
    for lots in (20,60):
        for sc in ("single","double","triple"):
            group=f"{lots}/{sc}"
            seeds=roster[group+"/evaluation"]["seeds"]
            require(len(set(seeds))==10000,"Frozen reward evaluation roster changed.")
            y_list=[]
            prob={k:[] for k in paths}
            for offset in range(0,len(seeds),64):
                key=f"batches/{lots}_{sc}_{offset:05d}.npz"
                f=verified(BENCHMARK,key,sha_map[key])
                with np.load(f,allow_pickle=False) as z:
                    eps=z["episodes"].reshape(-1,7)
                    ids=eps["first_decision"]
                    obs=z["observations"][ids]
                    step=z["decisions"][ids]
                    y=eps["initial_buy"][:,0]
                    require(np.array_equal(eps["seed"][:,0],seeds[offset:offset+64])
                            and (eps["seed"]==eps["seed"][:,0,None]).all()
                            and np.array_equal(step["buy"],eps["initial_buy"]) and (step["buy"]==y[:,None]).all()
                            and (step["time"]==0).all() and (step["recent_reversal"]==-1).all()
                            and (obs==obs[:,0,None,:]).all() and (eps["reset_sha256"]==eps["reset_sha256"][:,0,None]).all(),
                            "Dynamic 5s same-seed native pre-reversal join failed.")
                    y_list.extend(y.tolist())
                    x=features(obs[:,0,:])
                    for model,(policy,tag) in paths.items():
                        p=step["probability_buy"][:,policy]
                        replay=models[lots,model].predict(x)[2]
                        expert = np.where(p <= .2, 2, np.where(p >= .6, 1, 0))
                        require(np.max(abs(replay-p))<2e-15
                                and np.array_equal(step["probability_buy"][:,policy-1],p)
                                and np.array_equal(step["expert"][:,policy],expert),
                                "Dynamic 5s frozen score or initial ternary route mismatch.")
                        prob[model].extend(p.tolist())
            for model,(policy,tag) in paths.items():
                r=add(lots,f"Dynamic 5s 10K reward cohort {sc}","initial Hybrid reset; same seed/threshold as standalone",
                      5,models[lots,model],seeds,y_list,prob[model],name,uses_fitted_checkpoint_as_serialized=True)
                r["published_metric_reproduced"]=confirm(r,published[group]["reset"][tag])
            if lots==60:
                observed=[binary[sc,s] for s in seeds]
                require([x[0] for x in observed]==y_list and np.max(np.abs(np.asarray([x[1] for x in observed])-prob["Static-5s"]))<2e-15,
                        "Binary and frozen Hybrid reset scores or observed directions differ.")
                r=add(60,f"Dynamic 5s Binary-Immediate {sc}","archived t=0 Binary classification; binary activation differs from ternary metrics",
                      5,models[60,"Static-5s"],seeds,y_list,[x[1] for x in observed],f"{AUDIT60.name}/{binary_file}",
                      equal_to_new_hybrid_probability=True,activation_policy="binary p>=0.5")
                r.update(binary_router_correct_specialist=r["buy_as_buy"]+r["sell_as_sell"],
                         binary_router_wrong_specialist=r["buy_as_sell"]+r["sell_as_buy"],
                         binary_router_abstain=0, ternary_metrics_use_fixed_hybrid_thresholds=True)
            print(f"[archives] {group} independent original 10K reset scores verified",flush=True)


def source_code():
    pairs=[
      ("simulation/agents.py","simulation/agents.py"),
      ("simulation/market_gym.py","simulation/market_gym.py"),
      ("limit_order_book/limit_order_book.py","limit_order_book/limit_order_book.py"),
      ("config/config.py","config/config.py"),
      ("initial_shape/noise_flow_65.npz","initial_shape/noise_flow_65.npz"),
      ("strategic_router_phase4b.py","regimemoe/routing/static/strategic_router_phase4b.py"),
      ("strategic60_selector_common.py","regimemoe/routing/static/strategic60_selector_common.py"),
      ("dynamic_strategic.py","regimemoe/environments/dynamic/dynamic_strategic.py")]
    def git(*args):
        return subprocess.run(["git",*args],cwd=ROOT,check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE).stdout
    project_prefix=git("rev-parse","--show-prefix").decode().strip()
    ref=git("rev-parse","Paper").decode().strip()
    tracked=[]
    import ast
    for old,working in pairs:
        current=(ROOT/working).read_bytes()
        data=[]
        for revision in (ref,"6361afb84815a527f8f53eb4752cdca0390a9add"):
            command=subprocess.run(["git","show",f"{revision}:{project_prefix}{old}"],cwd=ROOT,
                                   stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=False)
            if command.returncode:
                data.append(dict(ref=revision,available=False))
                continue
            prior=command.stdout
            functional={}
            if old.endswith(".py") and ("routing/static/" in working or old=="dynamic_strategic.py"):
                def declarations(blob):
                    return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(blob.decode("utf-8"))
                            .body if isinstance(n,(ast.ClassDef,ast.FunctionDef))}
                outs,ins=declarations(prior),declarations(current)
                picked={"FrozenClassifier","FrozenNormalizer","choose_probability","extract_features","DynamicStrategicAgent","Market"}
                functional={name:outs[name]==ins[name] for name in outs.keys()&ins.keys()&picked}
            data.append(dict(ref=revision,available=True,bytes_sha256=hashlib.sha256(prior).hexdigest(),
                byte_equal=prior==current,lf_normalized_equal=prior.replace(b"\r\n",b"\n")==current.replace(b"\r\n",b"\n"),
                compared_definitions=functional))
        tracked.append(dict(old=old,working=working,working_sha256=hashlib.sha256(current).hexdigest(),history=data))
    path=MANIFESTS/"paper_vs_migrated_source.json"
    report=dict(HEAD=git("rev-parse","HEAD").decode().strip(),Paper=ref,tracked=tracked)
    if path.exists():
        require(artifact(path)==report,"Paper or migrated source identity changed during the audit.")
    else:
        seal(path,report)


def write_results(models):
    seed_history=artifact(TRAINING/"manifests/seed_manifest.json")["seed_blocks"]
    matches=defaultdict(list)
    p=artifact(DIAG/"matched_archive_evidence.json")
    pilot=defaultdict(dict)
    for r in csv_rows(TABLES/"archived_matched_pilot_resets.csv"):
        pilot[int(r["inventory"])][int(r["seed"])]=r["initial_regime"]=="buy"
    for (lots,name),pop in POPULATIONS.items():
        s=set(pop)
        k=name.startswith("Independent")
        fit=set(seed_history[f"{lots}/TRAIN"]["seeds"])
        dev=set(seed_history[f"{lots}/DEVELOPMENT"]["seeds"])
        test=set(seed_history[f"{lots}/TEST"]["seeds"])
        cross=len(s&set(pilot[lots]))
        require(not (s&(fit|dev)) and (s==test if k else not(s&test)) and cross==0,
                "Unexpected overlap across frozen classifier role or across the matched pilot.")
        matches[lots].append(dict(inventory=lots,cohort=name,distinct_seeds=len(s),BUY=sum(pop.values()),SELL=len(s)-sum(pop.values()),
            with_pilot_cohort=cross,with_5s_TRAIN=len(s&fit),with_5s_DEVELOPMENT=len(s&dev),with_5s_TEST=len(s&test),
            native_t=0,all_labels_match_native_available=True,global_history="unverified"))
    for lots in (20,60):
        entries=[(key,ids) for key,ids in POPULATIONS.items() if key[0]==lots]
        for a,(i,aa) in enumerate(entries):
            for j,bb in entries[a+1:]:
                overlap=set(aa)&set(bb)
                intentional=i[1].replace("Binary-Immediate","10K reward cohort")==j[1] or j[1].replace("Binary-Immediate","10K reward cohort")==i[1]
                hypoth=10000 if intentional else 0
                require(len(overlap)==hypoth and all(aa[s]==bb[s] for s in overlap),"Unexpected cohort overlap or shared classification label disagreement.")
        matches[lots].append(dict(inventory=lots,cohort="matched Dynamic pilots 15s and 5s",distinct_seeds=len(pilot[lots]),
            BUY=sum(pilot[lots].values()),SELL=len(pilot[lots])-sum(pilot[lots].values()),
            with_pilot_cohort=len(pilot[lots]),with_5s_TRAIN=0,with_5s_DEVELOPMENT=0,with_5s_TEST=0,
            native_t=0,all_labels_match_native_available=True,global_history="unverified"))
    csv_write(TABLES/"archived_auc_metrics.csv",list(EMITTED.values()))
    csv_write(TABLES/"archived_probability_calibration.csv",CAL)
    csv_write(TABLES/"label_alignment_audit.csv",[row for rows in matches.values() for row in rows])
    desc={"20":dict(source=PHASE4A.name,training="development-only logistic_3, stratified OOF; final model fit on 256",
                 calibration="fixed R1 Phase1 moments on 1,024 calibration seeds with 7,167 pre-action decisions",
                 training_start=430000000,secondary_start=440000000,secondary_count=512,dataset_provenance_sha256=sha(PHASE4A/"dataset_provenance.json")),
          "60":dict(source=CLASS60.name,training="development-only logistic_3, stratified OOF; final model fit on 256",
                 calibration="fixed native frozen-G moments on 1,024 calibration seeds with 6,733 pre-action decisions",
                 training_start=3010000000,secondary_start=3020000000,secondary_count=512,dataset_provenance_sha256=sha(CLASS60/"dataset_provenance.json"))}
    seal(MANIFESTS/"original_auc_provenance.json",dict(status="PASS",unit="one native t=0 observation per evaluated seed",
        weights="no reset resampling or class/sample reweighting for AUC; original episode weighting reduces to 1",
        auc="fraction of BUY/SELL pairs ranked correctly plus half for tied scores",
        archival_metrics=list(EMITTED.values()),old_classifier_training_and_evaluation=desc,
        frozen_identities={f"{k[0]}/{k[1]}":v.identity for k,v in models.items()},
        matched_dynamic_pilot_metrics=p["independent_metrics"],global_history="unverified",
        same_seed_note="Only Dynamic pilot clocks share seeds by design; Binary reset reuses the original 5s 10K archive population. The 15s original secondary and 5s TEST samples are disjoint."))
    print(f"[provenance] {len(EMITTED)} archived metric rows verified for both inventories",flush=True)


def main():
    models=load_models()
    for lots in (20,60):
        historical(lots,models)
        frozen_test(lots,models)
        reproduction(lots,models)
    source_code()
    original_5s(models)
    write_results(models)


if __name__=="__main__":
    main()
