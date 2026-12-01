
"""Four-configuration state equality, native window reconstruction and frozen classifier interventions."""
import gzip
import hashlib
import json

import numpy as np

from audit_reset_io import DIAG, MANIFESTS, TABLES, read, require, seal, sha
from reset_static_models import FEATURES, classify, csv_write, features, load_models, metrics

ENVS = ("stationary15","dynamic15","stationary5","dynamic5")
PAIRS = (("stationary15","dynamic15"),("stationary5","dynamic5"),("stationary15","stationary5"),("dynamic15","dynamic5"))
REPRESENTATIONS = {"15s":(0,0), "5s":(1,1), "5s MOF plus 15s drift":(1,0), "15s MOF plus 5s drift":(0,1)}


def signature(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def obs(array):
    data=bytes.fromhex(array["bytes_hex"])
    return np.frombuffer(data,dtype=np.dtype(array["dtype"])).reshape(array["shape"])


def physical_window(history,seconds):
    t=np.asarray(history["time_stamps"])
    mask=(t>=-seconds)&(t<=0)
    masked=t[mask]
    require(len(masked)>0 and float(t.max())<=0,"The captured reset has no admissible native window.")
    use=np.flatnonzero(mask)[0]
    endpoints=np.asarray(history["best_bid_prices"],float)+np.asarray(history["best_ask_prices"],float)
    def imbalance(b,s):
        # The native extractor zips each log with timestamps. Limit/cancel
        # series are sparse objects of unequal length, so preserve that behavior.
        a=sum(v for v,ts in zip(history[b],t) if -seconds<=ts<=0)
        z=sum(v for v,ts in zip(history[s],t) if -seconds<=ts<=0)
        return (a-z)/(a+z) if a+z else 0.
    raw=np.array([imbalance("market_buy","market_sell"),imbalance("limit_buy","limit_sell"),
                   imbalance("cancellation_limit_sell","cancellation_limit_buy"),(endpoints[-1]-endpoints[use])/20],dtype=np.float32)
    return raw,float(masked[0]),float(masked[-1])


def coordinate(x,lots):
    names = ["time/horizon","remaining/parent","bid_drift_from_reset_bid","midpoint_drift_from_reset_mid","spread/10","depth_imbalance"]
    names += [f"{side}_normalized_depth_{k}" for side in ("buy","sell") for k in range(1,6)]
    names += [f"execution_order_allocation_{k}" for k in range(7)]
    names += [f"lot_order_level_{k}" for k in range(lots)]
    names += [f"lot_queue_position_{k}" for k in range(lots)]
    names += ["market_order_imbalance","limit_order_imbalance","cancel_imbalance","short_midpoint_drift/10"]
    return names[x]


def gather():
    audit=read(DIAG/"probe_complete.json")
    file=DIAG/"native_reset_snapshots.jsonl.gz"
    require(audit["status"]=="PASS" and sha(file)==audit["reset_snapshots_sha256"]
            and audit["market_state_discrepancies"]==[],"Matched native reset state differed or probe archive changed.")
    roster=read(MANIFESTS/"matched_seed_manifest.json")
    plan={(r["inventory"],r["seed"]):r for r in roster["records"]}
    base={}
    state_rows=[]
    interval_rows=[]
    for r in read_lines(file):
        lots,seed = r["inventory"],r["seed"]
        key=(lots,seed)
        pre=plan[key]
        native=r["common_market_state"]
        true=native["true_initial_direction"]
        require(r["initial_direction"]==pre["direction"]==true and key not in base
                and [v for v in r["alternative_market_values"].values() if v]==[],
                "Archived tuples do not support a common reset state.")
        values={k:obs(r["variants"][k]["native_observation"]) for k in ENVS}
        require(set(a.shape for a in values.values())=={({20:67,60:147}[lots],)},"Bad array shape in reset playback.")
        for a,b in PAIRS:
            first=values[a]
            second=values[b]
            idx=np.flatnonzero(first.view(np.uint32)!=second.view(np.uint32))
            if r["variants"][a]["clock"] == r["variants"][b]["clock"]:
                require(not len(idx),"Switch scheduling altered a pre-action observation.")
            else:
                require((idx>=len(first)-4).all(),"Changing clock changed a window-independent native field.")
            state_rows.append(dict(inventory=lots,seed=seed,scenario=r["scenario"],cohort_seeds_per_inventory=256,
                    label=true,native_time=0,elapsed_from_initial_book_seconds=15,baseline=a,candidate=b,
                    bid=native["quote"][0],ask=native["quote"][1],midpoint=sum(native["quote"])/2,
                    remaining_lots=native["account"]["volume"],active_order_lots=native["account"]["active_volume"],
                    cumulative_proceeds_reward_reference_account=native["account"]["cummulative_reward"],
                    physical_book_sha256=signature(native["book"]),native_processed_order_sequence_sha256=signature(native["orders"]),
                    native_aggregated_history_sha256=signature(native["history"]),initial_rng_sha256=signature(native["rng_before"]),
                    pre_action_rng_sha256=signature(native["rng_after"]),initial_queue_sha256=signature(native["root_queue"]),
                    execution_account_sha256=signature(native["account"]),warmup_strategic_order_event_times=json.dumps(native["warmup_strategic_events"]),
                    warmup_logged_orders=len(native["orders"]),same_market_state=True,
                    observation_bits_equal=not len(idx),mismatched_observation_indices="|".join(map(str,idx)),
                    first_differing_observation_index=int(idx[0]) if len(idx) else None,
                    first_differing_field=coordinate(idx[0],lots) if len(idx) else None,
                    first_observation_difference_native_seconds=0 if len(idx) else None,
                    max_abs_observation_difference=float(np.max(np.abs(first.astype(float)-second))),
                    pending_future_queue_equal=r["variants"][a]["pending_queue"]==r["variants"][b]["pending_queue"],
                    baseline_observation_sha256=r["variants"][a]["archive_observation_sha256"],
                    candidate_observation_sha256=r["variants"][b]["archive_observation_sha256"]))
        for seconds in (15,5):
            info=r["variants"][f"dynamic{seconds}"]["window"]
            val,lo,hi=physical_window(native["history"],seconds)
            selection=[x for x in native["warmup_strategic_events"] if -seconds<=x<=0]
            require(val.tobytes()==values[f"dynamic{seconds}"][-4:].tobytes()
                    and lo==info["first_logged_timestamp"] and hi==info["last_logged_timestamp"],
                    "Read-back of underlying native history does not reconstruct returned characteristics.")
            history=native["history"]
            interval_rows.append(dict(inventory=lots,scenario=r["scenario"],seed=seed,cohort_seeds_per_inventory=256,
                representation=f"{seconds}s",native_time=0,pre_action=True,initial_regime=true,
                **info,native_strategic_events_in_window=len(selection),strategic_event_timestamps=json.dumps(selection),
                native_history_timestamp_rows=len(history["time_stamps"]),
                requested_market_buy_log_rows=len(history["market_buy"]),
                requested_limit_buy_log_rows=len(history["limit_buy"]),
                cancellation_buy_log_rows=len(history["cancellation_limit_buy"]),
                observed_market_flow_imbalance=float(val[0]),native_limit_flow_imbalance=float(val[1]),
                native_cancellation_imbalance=float(val[2]),short_drift_price_units=float(val[3]*np.float32(10)),
                raw_cumulative_mid_drift=0,depth_imbalance=float(values[f"dynamic{seconds}"][5])))
        base[key]=dict(label=true=="buy",scenario=r["scenario"],native=values)
    require(set(base)==set(plan),"Reset snapshot cohort incomplete.")
    return base, state_rows, interval_rows


def raw_fields(base):
    rows=[]
    for lots in (20,60):
        rr=[v["native"] for k,v in base.items() if k[0]==lots]
        for a,b in PAIRS:
            x,y=(np.stack([r[name] for r in rr]) for name in (a,b))
            for j in range(x.shape[-1]):
                result=np.abs(y[:,j].astype(float)-x[:,j])
                bits=y[:,j].view(np.uint32)!=x[:,j].view(np.uint32)
                rows.append(dict(inventory=lots,cohort="matched reset probes",n=len(x),native_t=0,elapsed_warmup=15,
                    baseline=a,candidate=b,coordinate=j,field=coordinate(j,lots),bit_mismatch=int(bits.sum()),
                    mean_abs_difference=float(result.mean()),max_abs_difference=float(result.max())))
    return rows


def score_grid(base,models):
    metric_rows=[]
    calibration_rows=[]
    input_rows=[]
    gap_rows=[]
    effects=[]
    for lots in (20,60):
        cohort={key[1]:r for key,r in base.items() if key[0]==lots}
        seeds=sorted(cohort)
        y=np.asarray([cohort[s]["label"] for s in seeds],bool)
        raw15, raw5=(features(np.stack([cohort[s]["native"][f"dynamic{x}"] for s in seeds])) for x in (15,5))
        for name in ("Static-Old","Static-5s"):
            model=models[lots,name]
            p_by={}
            enriched={}
            short = "15s" if name == "Static-Old" else "5s"
            for representation,(use_m,use_d) in REPRESENTATIONS.items():
                x=np.column_stack(((raw5 if use_m else raw15)[:,0],(raw5 if use_d else raw15)[:,1],raw15[:,2]))
                z,logit,p=model.predict(x)
                p_by[representation]=p
                enriched[representation]=(x,z,logit)
                m,cal=metrics(y,p)
                meta=dict(inventory=lots,cohort="four-way matched reset only, archived Phase 2A seed subset",
                          representation=representation,model=name,clock_trained=short,n_seeds=len(seeds),
                          native_t=0,elapsed_warmup_seconds=15,positive_class="BUY",
                          classifier_sha256=model.classifier,normalizer_sha256=model.normalizer)
                metric_rows.append(dict(meta,**m,semantic_scope="native model/clock" if representation==short else "frozen feature intervention"))
                calibration_rows.extend(dict(meta,**row) for row in cal)
                routes=classify(p)
                for j,seed in enumerate(seeds):
                    input_rows.append(dict(meta,seed=seed,scenario=cohort[seed]["scenario"],true_BUY=int(y[j]),
                        raw_mof=float(x[j,0]),raw_short_drift=float(x[j,1]),cumulative_midpoint_drift=float(x[j,2]),
                        normalized_mof=float(z[j,0]),normalized_short_drift=float(z[j,1]),normalized_cumulative_drift=float(z[j,2]),
                        decision_score=float(logit[j]),probability_buy=float(p[j]),
                        binary_prediction="BUY" if p[j]>=.5 else "SELL",initial_hybrid_expert=routes[j]))
            p15,p5=p_by["15s"],p_by["5s"]
            pm,pd=p_by["5s MOF plus 15s drift"],p_by["15s MOF plus 5s drift"]
            c_m=((pm-p15)+(p5-pd))/2
            c_d=((pd-p15)+(p5-pm))/2
            x15,z15,l15=enriched["15s"]
            x5,z5,l5=enriched["5s"]
            log_components=(z5-z15)*model.coefficient
            require(np.max(np.abs(c_m+c_d-(p5-p15)))<1e-15
                    and np.max(np.abs(log_components.sum(1)-(l5-l15)))<2e-14,
                    "The frozen feature bridge failed.")
            plan={int(r["seed"]):r for r in read(MANIFESTS/"matched_seed_manifest.json")["records"] if r["inventory"]==lots}
            for j,seed in enumerate(seeds):
                if name=="Static-Old":
                    for sec,p in ((15,p15[j]),(5,p5[j])):
                        archive=plan[seed][f"archive{sec}"]
                        require(abs(float(p)-archive["probability"])<2e-15 and str(classify(p))==archive["expert"],
                               "Matched reset probe does not reproduce archived score/expert.")
                gap_rows.append(dict(inventory=lots,seed=seed,scenario=cohort[seed]["scenario"],n_seeds=len(seeds),
                    native_t=0,true_BUY=int(y[j]),model=name,classifier_sha256=model.classifier,normalizer_sha256=model.normalizer,
                    from_representation="15s",to_representation="5s",old_probability=float(p15[j]),changed_probability=float(p5[j]),
                    probability_difference=float(p5[j]-p15[j]),mof_probability_component=float(c_m[j]),
                    drift_probability_component=float(c_d[j]),mof_logit_component=float(log_components[j,0]),
                    drift_logit_component=float(log_components[j,1]),cumulative_logit_component=float(log_components[j,2]),
                    binary_flip_15_to_5=bool((p15[j]>=.5)!=(p5[j]>=.5)),hybrid_assignment_change=str(classify(p15[j]))!=str(classify(p5[j]))))
            for label,mask in (("ALL",np.ones(len(y),bool)),("BUY",y),("SELL",~y)):
                for j,field in enumerate(FEATURES):
                    pcomp=(c_m,c_d,np.zeros(len(y)))[j]
                    logcomp=log_components[:,j]
                    delta=x5[:,j].astype(float)-x15[:,j]
                    effects.append(dict(inventory=lots,model=name,classifier_sha256=model.classifier,
                        normalizer_sha256=model.normalizer,cohort="matched reset probes",from_representation="15s",to_representation="5s",
                        label=label,n=int(mask.sum()),native_t=0,feature=field,changed_seed_count=int((delta[mask]!=0).sum()),
                        native_values_median_15s=float(np.median(x15[mask,j])),native_values_median_5s=float(np.median(x5[mask,j])),
                        raw_max_abs_difference=float(np.max(np.abs(delta[mask]))),raw_mean_abs_difference=float(np.abs(delta[mask]).mean()),
                        z_max_abs_difference=float(np.max(np.abs((z5-z15)[mask,j]))),
                        mean_signed_logit_component=float(logcomp[mask].mean()),mean_abs_logit_component=float(np.abs(logcomp[mask]).mean()),
                        max_abs_logit_component=float(np.max(np.abs(logcomp[mask]))),mean_signed_probability_component=float(pcomp[mask].mean()),
                        mean_abs_probability_component=float(np.abs(pcomp[mask]).mean()),max_abs_probability_component=float(np.abs(pcomp[mask]).max()),
                        probability_component_method="mean of two orders of changing MOF and drift on the same reset"))
    return metric_rows,calibration_rows,input_rows,gap_rows,effects


def timeline():
    data=[]
    for cfg in ENVS:
        dt=15 if cfg.endswith("15") else 5
        dynamic=cfg.startswith("dynamic")
        future="30, 45 or 75, per archived schedule" if dynamic else None
        data.append(dict(configuration=cfg,actually_used_in_normative_comparison=True,
            initial_book_native_time=-15,initial_book_episode_relative=-15,elapsed_from_warmup_start_book=0,
            noise_agent_initial_native_time=-15,strategic_draw_native_time="during reset before first event pop; no scheduled draw timestamp",
            first_strategic_order_native_time=-15,last_processed_strategic_order_before_reset=-3,
            strategic_event_cadence=3,warmup_elapsed_seconds=15,first_returned_observation_native_time=0,
            first_returned_observation_episode_relative=0,first_reset_elapsed_from_warmup_start=15,
            first_execution_decision_and_submission_native_time=0,first_execution_decision_episode_relative=0,
            first_possible_fill_in_order_match_native_time=0,first_nominal_next_pre_action_settlement_native_time=dt,
            early_stop_shortens_first_settlement=True,first_scheduled_reversal_native_time=future,
            engineered_market_window=f"[{-dt},0]",first_decision_normalized_clock=0,normalization="t/150",
            equal_timestamp_queue="observation(-1), RL(0), Noise(1) if due, Strategic(2) if due"))
    data.append(dict(configuration="unadapted native 5s constructor only",actually_used_in_normative_comparison=False,
                     initial_book_native_time=-5,noise_agent_initial_native_time=-5,first_strategic_order_native_time=-5,
                     warmup_elapsed_seconds=5,first_returned_observation_native_time=0,engineered_market_window="[-5,0]",
                     equal_timestamp_queue="constructor source only; archived 5s adjusts instance warmup before reset"))
    return data


def read_lines(path):
    with gzip.open(path,"rt",encoding="utf-8",newline="") as f:
        yield from (json.loads(line) for line in f)


def main():
    models=load_models()
    base,state,windows=gather()
    comparison=raw_fields(base)
    metrics,cal,inputs,gaps,effects=score_grid(base,models)
    outputs={"reset_timeline_comparison":timeline(),"reset_native_state_comparison":state,
        "raw_observation_comparison":comparison,"feature_lookback_comparison":windows,
        "classifier_cross_evaluation":metrics,"classifier_calibration_by_window":cal,
        "classifier_input_comparison":inputs,"probability_divergence":gaps,"feature_effect_on_frozen_probability":effects}
    for name,rows in outputs.items():
        csv_write(TABLES/(name+".csv"),rows)
    pair_status={}
    for lots in (20,60):
        for a,b in PAIRS:
            sub=[r for r in state if (r["inventory"],r["baseline"],r["candidate"])==(lots,a,b)]
            pair_status[f"{lots}/{a}/{b}"]=dict(n=len(sub),market_states_equal=sum(r["same_market_state"] for r in sub),
               observations_equal=sum(r["observation_bits_equal"] for r in sub),
               max_abs_raw_diff=max(r["max_abs_observation_difference"] for r in sub),
               future_observation_queue_equal=sum(r["pending_future_queue_equal"] for r in sub))
    seal(DIAG/"root_cause_evidence.json",dict(status="PASS",primary_controlled_diagnosis="FEATURE LOOKBACK MISMATCH",
        current_classifiers_and_normalizers_frozen=True,first_affected_layer="native reset observation lookback-dependent slots at t=0",
        native_probe_count=2048,completed_native_execution_episodes=0,matched_state_pairs=pair_status,
        all_same_schedule_labels_and_probes=512,all_frozen_cross_evaluation=metrics,
        all_feature_attribution_summaries=effects,tables_sha256={name+".csv":sha(TABLES/(name+".csv")) for name in outputs}))
    print(f"[controlled] Exact market-state comparisons across {len(base):,} matched seed groups and {len(metrics):,} frozen model/window metrics",flush=True)


if __name__=="__main__":
    main()
