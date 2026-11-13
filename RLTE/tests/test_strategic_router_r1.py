"""Focused CPU/native R1-Total tests; no expert training or parameter search."""
from __future__ import annotations
import argparse
import bisect
import copy
import inspect
import json
import random
import sys
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from regimemoe.routing.r1 import strategic_router_r1_common as r
from diagnostics import pressure_inspection as diagnostic

INPUTS=None
OUTPUT=None
SEED_START=None
CALIBRATION=None


def synthetic_statistics():
    moment=r.StreamingMoments();moment.update(np.array([[-1.,-2.,-1.],[1.,2.,5.],[0.,0.,2.]]))
    return moment.statistics()


def rng_hash():
    return diagnostic.digest(dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state()))


def native_episode(policy,seed,instrumented):
    settings=SimpleNamespace(num_lots=20,terminal_time=150,time_delta=15,drop_feature=None)
    env=r.environment(settings,'strategic',seed)
    calls=[0];targets=[];observations=[];infos=[];actions=[];signals=[]
    observation_code=env.agents['rl_agent'].get_observation.__func__.__code__
    order_code=env.agents['rl_agent'].generate_order.__func__.__code__
    original_profile=sys.getprofile()
    def profile(frame,event,arg):
        if event=='call' and frame.f_code is observation_code:calls[0]+=1
        if event=='return' and frame.f_code is order_code and 'target_volumes' in frame.f_locals:
            loc=frame.f_locals
            expected=r.rounded_lots(np.asarray(loc['action']),float(loc['self'].volume))
            if instrumented:r.require(expected==loc['target_volumes'],'Native integer-lot rounding mismatch.')
            targets.append(dict(time=float(loc['time']),native=[int(v) for v in loc['target_volumes']],expected=expected))
    sys.setprofile(profile)
    try:
        obs,info=env.reset()
        for _ in range(10):
            observations.append(obs.copy());infos.append(copy.deepcopy(info))
            x=torch.as_tensor(obs,dtype=torch.float32,device=INPUTS.device).unsqueeze(0)
            if instrumented:
                before=obs.copy();logs=diagnostic.digest({k:v for k,v in vars(env.lob.data).items() if k!='orders'})
                raw=r.extract_r1_total(obs)
                np.testing.assert_array_equal(before,obs)
                r.require(logs==diagnostic.digest({k:v for k,v in vars(env.lob.data).items() if k!='orders'}),'Adapter mutated native log views.')
                lob=env.lob;t=float(info['time']);ts=np.array(lob.data.time_stamps)
                r.require(ts.max()<=t,'Future event in current state.')
                mask=(ts>=t-15)&(ts<=t);buy=np.array(lob.data.market_buy)[mask].sum();sell=np.array(lob.data.market_sell)[mask].sum()
                np.testing.assert_equal(raw[0],np.float32((buy-sell)/(buy+sell) if buy+sell else 0.))
                index=bisect.bisect_left(lob.data.time_stamps,t-15)
                mid=(lob.data.best_bid_prices[-1]+lob.data.best_ask_prices[-1])/2
                old=(lob.data.best_bid_prices[index]+lob.data.best_ask_prices[index])/2
                np.testing.assert_allclose(raw[1],mid-old,atol=1e-6,rtol=0)
                np.testing.assert_allclose(raw[2],mid-env.agents['rl_agent'].reference_mid_price,atol=1e-6,rtol=0)
                signals.append(raw.tolist())
            with torch.inference_mode():
                if policy is None:
                    action=INPUTS.experts['generalist'].sample(x,True)[0]
                elif instrumented:
                    action,_=policy(x)
                else:
                    # Independent approved extraction; original native MoE path.
                    raw=torch.stack((x[:,63],x[:,66]*10.,x[:,3]*10.),-1)
                    action,_=policy.model(x,raw,deterministic=True)
            r.validate_actions(action);action=action[0].cpu().numpy().copy();actions.append(action.copy())
            obs,reward,terminated,truncated,info=env.step(action)
            if terminated or truncated:break
        else:
            r.require(info['volume']==0,'Native episode did not terminate.')
        observations.append(obs.copy());infos.append(copy.deepcopy(info))
        r.require(info['volume']==0 and calls[0]==len(observations),'Inventory or extra observation call.')
        return dict(signature=diagnostic.native_signature(env,observations,infos,actions,calls[0]),
            signals=signals,targets=targets,
            native_direction_for_diagnostics_only=str(env.agents['strategic_agent'].direction))
    finally:
        sys.setprofile(original_profile);env.close()


class PreCalibration(unittest.TestCase):
    def test_01_indices_order_units_numpy_torch_and_batch(self):
        x=np.zeros((3,67),np.float32);x[:,0]=.2;x[:,63]=[.2,-.4,0.];x[:,66]=[.15,-.05,.1];x[:,3]=[.3,-.1,0.]
        expected=np.stack((x[:,63],x[:,66]*10,x[:,3]*10),-1)
        np.testing.assert_array_equal(r.extract_r1_total(x),expected)
        torch.testing.assert_close(r.extract_r1_total(torch.tensor(x)),torch.tensor(expected),rtol=0,atol=0)
        np.testing.assert_array_equal(r.extract_r1_total(x[1]),expected[1])
        self.assertEqual(r.FEATURE_NAMES,('total_mof','short_term_price_drift','cumulative_price_change'))

    def test_02_reset_zero_short_warmup_empty_window_and_rejections(self):
        x=np.zeros(67,np.float32);x[66]=.15
        np.testing.assert_array_equal(r.extract_r1_total(x),[0.,1.5,0.])
        # No-order windows are native MOF0; adapter must preserve0 without division.
        self.assertEqual(r.extract_r1_total(x)[0],0.)
        x[3]=.1
        with self.assertRaises(ValueError):r.extract_r1_total(x)
        for value in [np.zeros(66,np.float32),np.zeros((2,66),np.float32),np.full(67,np.nan),np.zeros(67,int)]:
            with self.assertRaises(ValueError):r.extract_r1_total(value)

    def test_03_no_observation_mutation_rng_or_privileged_inputs(self):
        x=np.linspace(-.2,.3,4*67,dtype=np.float32).reshape(4,67);before=x.copy();rng=rng_hash()
        y=r.extract_r1_total(x);y[:]=99
        np.testing.assert_array_equal(x,before);self.assertEqual(rng,rng_hash())
        self.assertEqual(list(inspect.signature(r.extract_r1_total).parameters),['observations'])
        self.assertEqual(list(inspect.signature(r.R1Policy.__call__).parameters),['self','observations'])

    def test_04_streaming_population_variance_chunking_and_floor(self):
        x=np.random.default_rng(46).normal(size=(207,3));m=r.StreamingMoments()
        for chunk in np.array_split(x,13):m.update(chunk)
        np.testing.assert_allclose(m.mean,x.mean(0),atol=1e-14,rtol=1e-14)
        np.testing.assert_allclose(m.statistics()['population_std'],x.std(0,ddof=0),atol=1e-14,rtol=1e-14)
        z=r.StreamingMoments();z.update(np.zeros((8,3)));self.assertEqual(z.statistics()['effective_std'],[1e-6]*3)
        self.assertEqual(z.statistics()['count'],8)
        with self.assertRaises(ValueError):m.update([[1.,float('nan'),0.]])

    def test_05_normalization_raw_vs_standardized_reset_and_guard(self):
        stats=synthetic_statistics();norm=r.normalizer_from_statistics(stats)
        x=torch.tensor([[0.,0.,0.],[1.,2.,3.]])
        torch.testing.assert_close(norm(x),(x-norm.mean)/norm.std,rtol=0,atol=0)
        self.assertNotEqual(float(norm(x)[0,2]),0.)
        self.assertEqual(float(x[0,2]),0.)
        policy=r.R1Policy(INPUTS,norm)
        norm.mean[0]+=1.
        with self.assertRaises(ValueError):policy(torch.zeros((1,67)))

    def test_06_strict_pinned_experts_and_frozen_buffers(self):
        r.guard_experts(INPUTS)
        for name,expert in INPUTS.experts.items():
            self.assertEqual(r.state_hash(expert),r.PINS[name]['state_sha256'])
            state=dict(expert.state_dict());state.pop(next(iter(state)))
            with self.assertRaises(RuntimeError):copy.deepcopy(expert).load_state_dict(state,strict=True)

    def test_07_native_equations_defaults_order_and_simplex(self):
        policy=r.R1Policy(INPUTS,r.normalizer_from_statistics(synthetic_statistics(),INPUTS.device))
        x=torch.linspace(-.4,.6,3*67,device=INPUTS.device).reshape(3,67)
        action,detail=policy(x)
        self.assertEqual(tuple(policy.model.experts),r.EXPERT_ORDER)
        self.assertEqual(policy.model.router.parameter_vector().tolist(),r.DEFAULT_PARAMETERS)
        z=detail['normalized_signals'];alpha=torch.softmax(policy.model.router.beta,-1)
        ef=(torch.sigmoid((z-.5)/.5)*alpha).sum(-1);ea=(torch.sigmoid((-z-.5)/.5)*alpha).sum(-1)
        ev=torch.stack((ef,1-abs(ef-ea),ea),-1)
        torch.testing.assert_close(detail['weights'],ev/ev.sum(-1,keepdim=True),rtol=0,atol=0)
        for i,name in enumerate(r.EXPERT_ORDER):
            with torch.inference_mode():expected=INPUTS.experts[name].sample(x,True)[0]
            self.assertTrue(torch.equal(detail['expert_actions'][:,i],expected))
        torch.testing.assert_close(action,(detail['weights'].unsqueeze(-1)*detail['expert_actions']).sum(1),rtol=0,atol=0)
        r.validate_actions(action);policy.guard()

    def test_08_parameter_constraints_and_schema_rejections(self):
        _,native=r.backend();router=native.SoftSymbolicRouter()
        for bad in [np.zeros(9),np.full(9,np.nan),np.ones(8)]:
            with self.assertRaises(ValueError):router.set_parameters(bad)
        for mutate in [lambda v:v.update(schema='r0'),lambda v:v['ordered_signal_names'].reverse(),
                       lambda v:v['features'][1].update(units='divided_by10'),lambda v:v['features'][2].update(observation_index=66)]:
            schema=r.signal_schema();mutate(schema)
            with self.assertRaises(ValueError):r.validate_schema(schema)

    def test_09_native_integer_lot_conversion(self):
        self.assertEqual(r.rounded_lots(np.array([.025,.025,.05,.1,.2,.3,.3]),20),[0,0,1,2,4,6,7])
        self.assertEqual(r.rounded_lots(np.array([0.,0.,0.,0.,0.,0.,1.]),20),[0,0,0,0,0,0,20])
        with self.assertRaises(ValueError):r.rounded_lots(np.ones(7),20)

    def test_10_native_G_and_fused_R1_parity_units_rng_and_lots(self):
        policy=r.R1Policy(INPUTS,r.normalizer_from_statistics(synthetic_statistics(),INPUTS.device))
        before=rng_hash();cases=[];started=time.monotonic()
        for mode,candidate in [('G',None),('R1_default',policy)]:
            for offset in range(4):
                plain=native_episode(candidate,SEED_START+offset,False)
                observed=native_episode(candidate,SEED_START+offset,True)
                delta=diagnostic.first_difference(plain['signature'],observed['signature'])
                self.assertIsNone(delta,str(delta))
                self.assertTrue(all(x['native']==x['expected'] for x in observed['targets']))
                self.assertEqual(observed['signals'][0][2],0.)
                cases.append(dict(policy=mode,seed=SEED_START+offset,baseline=plain['signature'],instrumented=observed['signature'],
                    native_lot_targets=observed['targets'],reset_signals=observed['signals'][0]))
        self.assertEqual(rng_hash(),before);r.guard_experts(INPUTS);policy.guard()
        r.write_json_new(OUTPUT/'native_parity.json',dict(passed=True,cases=cases,seconds=time.monotonic()-started))

    def test_11_worker_slot_isolation_and_deterministic_replay(self):
        seeds=[SEED_START+i for i in range(16,20)];outputs=[]
        for workers in (1,2):
            pool=r.training.v6.CpuMarketPool(ROOT,20,workers,backend_module='regimemoe.routing.r1.strategic_router_r1_common',allowed_market='strategic')
            try:
                arrays,episodes,_=r.collect_jobs(pool,INPUTS,seeds)
                with self.assertRaises((ValueError,AssertionError)):
                    pool.exchange('start',[(0,'flow',seeds[0],None)])
            finally:pool.close()
            outputs.append((arrays,episodes))
        for key in outputs[0][0]:np.testing.assert_array_equal(outputs[0][0][key],outputs[1][0][key])
        self.assertEqual(outputs[0][1],outputs[1][1])
        arrays,episodes=outputs[0];self.assertEqual(len(arrays['signals']),sum(e['steps'] for e in episodes))
        self.assertTrue(all(e['remaining_inventory']==0 for e in episodes))
        self.assertEqual({e['seed'] for e in episodes},set(seeds))
        r.write_json_new(OUTPUT/'worker_parity.json',dict(passed=True,episodes=episodes,decision_counts=len(arrays['signals']),workers=[1,2]))

    def test_12_R0_numerical_regression_unchanged(self):
        base,native=r.backend();normal=base.SignalNormalizer().to(INPUTS.device)
        normal.load_state_dict(INPUTS.g_info['router_normalizer_state'],strict=True)
        old=base.RegimeMoE(INPUTS.experts,normal).to(INPUTS.device).eval()
        x=torch.linspace(-.2,.4,4*67,device=INPUTS.device).reshape(4,67)
        raw=torch.stack((x[:,5],x[:,63],x[:,66]*10),-1)
        with torch.inference_mode():action,details=old(x,raw,True)
        z=(raw-normal.mean)/normal.std
        mf=torch.sigmoid((z-.5)/.5);ma=torch.sigmoid((-z-.5)/.5)
        ef=mf.mean(-1);ea=ma.mean(-1);ev=torch.stack([ef,1-abs(ef-ea),ea],-1)
        torch.testing.assert_close(details['weights'],ev/ev.sum(-1,keepdim=True),atol=1e-7,rtol=0)
        torch.testing.assert_close(action,(details['weights'].unsqueeze(-1)*details['expert_actions']).sum(1),atol=0,rtol=0)
        self.assertEqual(native.SIGNAL_NAMES,('OBI','MOF','short_term_price_drift'))
        # R0 observation fast path keeps exactly its original order/units.
        env=SimpleNamespace(agents={'rl':SimpleNamespace(drop_feature=None)},execution_agent_id='rl')
        obs=x[0].cpu().numpy();expected=np.asarray([obs[5],obs[-4],obs[-1]*10],np.float32)
        np.testing.assert_array_equal(base.extract_router_signals(env,30.,obs),expected)
        r.guard_experts(INPUTS)

    def test_13_seed_separation_collision_failure_and_no_overwrite(self):
        blocks=r.seed_blocks();a,b=blocks.values();self.assertLess(a['start']+a['capacity'],b['start'])
        with self.assertRaises(ValueError):r.seed_blocks(380000000,380009999)
        root=OUTPUT/'collision_fixture';root.mkdir()
        r.write_json_new(root/'reservation.json',dict(seed_plan={'old':dict(start=380000050,capacity=10)}))
        audit=r.training.audit_tools.audit_seed_history([root],blocks)
        with self.assertRaises(r.training.audit_tools.SeedCollisionError):r.training.audit_tools.require_clean_audit(audit)
        r.write_json_new(OUTPUT/'exclusive.json',dict(original=True))
        with self.assertRaises(ValueError):r.write_json_new(OUTPUT/'exclusive.json',dict(original=False))
        self.assertEqual(r.read_json(OUTPUT/'exclusive.json'),dict(original=True))

    def test_14_no_calibration_selection_or_optimizer_path(self):
        source=inspect.getsource(r.collect_jobs)
        self.assertNotIn('direction_matches',source);self.assertNotIn('optimizer.step',source)
        x=np.zeros((2,67),np.float32);x[1,0]=.1;x[1,3]=.2
        policy=r.R1Policy(INPUTS,r.normalizer_from_statistics(synthetic_statistics(),INPUTS.device))
        with patch.object(r.backend()[0].SignalNormalizer,'fit',side_effect=AssertionError('No refit at inference')):
            policy(x);policy(x)
        r.guard_experts(INPUTS)


class PostCalibration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.normal,cls.cal=r.load_normalizer(CALIBRATION,INPUTS)
        cls.config=r.read_json(CALIBRATION/'calibration_config.json')
        cls.manifest=r.read_json(CALIBRATION/'calibration_seed_manifest.json')
        cls.stats=r.read_json(CALIBRATION/'calibration_statistics.json')
        cls.policy,cls.record=r.load_router(CALIBRATION,INPUTS)

    def test_15_valid_schema_artifact_and_frozen_statistics(self):
        self.assertEqual(self.config['episodes'],1024);self.assertEqual(self.stats['episodes'],1024)
        self.assertEqual(self.manifest['role'],'training_side_calibration')
        self.assertTrue(torch.equal(self.normal.mean,self.policy.model.normalizer.mean))
        self.assertEqual(self.record['status'],'default_unoptimized_phase1')
        self.assertFalse(self.record['bo_optimized']);self.assertFalse(self.record['final_evaluated'])
        self.policy.guard()

    def test_16_reject_R0_wrong_normalizer_order_units_missing_provenance(self):
        mutations=[lambda q:q.update(schema='r0'),lambda q:q['signal_schema']['ordered_signal_names'].reverse(),
            lambda q:q['signal_schema']['features'][2].update(units='observation_divided_by10'),
            lambda q:q.update(market=dict(r.MARKET,market='flow')),
            lambda q:q.update(architecture=dict(r.ARCHITECTURE,observation_dim=61)),
            lambda q:q.pop('population'),lambda q:q.pop('source_sha256'),
            lambda q:q.update(state_dict=copy.deepcopy(INPUTS.g_info['router_normalizer_state'])),
            lambda q:q['population'].update(role='diagnostic'),
            lambda q:q['seed_manifest'].update(selection='BUY_only')]
        for change in mutations:
            payload=copy.deepcopy(self.cal);change(payload)
            with self.assertRaises(ValueError):r.validate_normalizer_record(payload,self.config,self.manifest,self.stats)

    def test_17_reject_wrong_experts_parameters_normalizer_router_metadata(self):
        mutations=[lambda q:q.update(schema='r0'),lambda q:q['expert_order'].reverse(),
            lambda q:q['experts']['generalist'].update(file_sha256='0'*64),lambda q:q.pop('normalizer_sha256'),
            lambda q:q.update(parameters=[0.]*9),lambda q:q.update(parameters=[1.]*8),
            lambda q:q.update(parameters=[float('nan')]*9),lambda q:q.update(bo_optimized=True),
            lambda q:q['signal_schema']['ordered_signal_names'].reverse(),lambda q:q.pop('source_sha256')]
        for change in mutations:
            payload=copy.deepcopy(self.record);change(payload)
            with self.assertRaises(ValueError):r.validate_router_record(payload,CALIBRATION,INPUTS,self.normal)

    def test_18_recompute_entire_calibration_population_and_replay_private_smoke(self):
        moments=r.StreamingMoments();seeds=[];observations=[]
        manifest=r.read_json(CALIBRATION/'calibration_data_manifest.json')
        for item in manifest['batch_files']:
            if not item['path'].endswith('.npz'):continue
            with np.load(CALIBRATION/item['path'],allow_pickle=False) as arrays:
                self.assertTrue(np.array_equal(arrays['signals'],r.extract_r1_total(arrays['observations'])))
                self.assertTrue((arrays['inventory']>0).all())
                moments.update(arrays['signals']);seeds.extend(arrays['seeds'].tolist());observations.extend(arrays['signals'].astype(np.float64))
        self.assertEqual(set(seeds),set(self.manifest['seeds']))
        self.assertEqual(moments.count,self.stats['count'])
        np.testing.assert_allclose(moments.mean,self.stats['mean'],rtol=0,atol=0)
        np.testing.assert_allclose(np.asarray(observations).std(0),self.stats['population_std'],atol=1e-12,rtol=1e-12)
        raw=torch.zeros((1,3),device=INPUTS.device)
        torch.testing.assert_close(self.normal(raw)[0,2],-self.normal.mean[2]/self.normal.std[2],rtol=0,atol=0)

    def test_19_cuda_inference_if_available(self):
        if not torch.cuda.is_available():self.skipTest('CUDA unavailable; CPU native path verified.')
        inputs=SimpleNamespace(**vars(INPUTS));inputs.device='cuda'
        inputs.experts={k:copy.deepcopy(v).to('cuda').eval().requires_grad_(False) for k,v in INPUTS.experts.items()}
        cuda=r.R1Policy(inputs,r.normalizer_from_statistics(self.stats,'cuda'))
        with np.load(CALIBRATION/'smoke_observations.npz',allow_pickle=False) as arrays:x=arrays['observations'][:8]
        cpu_inputs=SimpleNamespace(**vars(INPUTS));cpu_inputs.device='cpu'
        cpu_inputs.experts={k:copy.deepcopy(v).to('cpu').eval().requires_grad_(False) for k,v in INPUTS.experts.items()}
        cpu=r.R1Policy(cpu_inputs,r.normalizer_from_statistics(self.stats,'cpu'))
        ac,_=cuda(x);ap,_=cpu(x)
        torch.testing.assert_close(ac.cpu(),ap,atol=2e-6,rtol=2e-5)
        cuda.guard();cpu.guard();self.policy.guard()
        r.write_json_new(OUTPUT/'cuda_smoke.json',dict(passed=True,scope='Inference-only CUDA batch on existing functional observations; no new trajectories.',
            max_action_difference=float((ac.cpu()-ap).abs().max()),expert_states_unchanged=True))

    def test_20_native_calibrated_router_parity(self):
        before=rng_hash();cases=[]
        for offset in (0,1):
            plain=native_episode(self.policy,SEED_START+offset,False)
            observed=native_episode(self.policy,SEED_START+offset,True)
            self.assertIsNone(diagnostic.first_difference(plain['signature'],observed['signature']))
            self.assertTrue(all(x['native']==x['expected'] for x in observed['targets']))
            cases.append(dict(seed=SEED_START+offset,baseline=plain['signature'],instrumented=observed['signature']))
        self.assertEqual(before,rng_hash());self.policy.guard()
        r.write_json_new(OUTPUT/'calibrated_native_parity.json',dict(passed=True,cases=cases))


def run_tests(inputs,output,seed_start,calibration=None):
    global INPUTS,OUTPUT,SEED_START,CALIBRATION
    INPUTS=inputs;OUTPUT=Path(output);SEED_START=seed_start;CALIBRATION=calibration
    cls=PreCalibration if calibration is None else PostCalibration
    before={k:r.state_hash(v) for k,v in INPUTS.experts.items()};start=time.monotonic()
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(cls))
    r.guard_experts(INPUTS)
    report=dict(passed=result.wasSuccessful(),tests_run=result.testsRun,seconds=time.monotonic()-start,
        stage='pre_calibration' if calibration is None else 'post_calibration',
        failures=[dict(test=str(t),detail=m) for t,m in result.errors+result.failures],
        skipped=[dict(test=str(t),reason=m) for t,m in result.skipped],
        experts_before=before,experts_after={k:r.state_hash(v) for k,v in INPUTS.experts.items()})
    r.write_json_new(OUTPUT/'test_results.json',report)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--phase-owner',type=Path,required=True);p.add_argument('--seed-start',type=int,default=390000000)
    args=p.parse_args();torch.set_num_threads(1)
    audit=r.seed_preflight(r.seed_blocks(380000000,args.seed_start),owner=args.phase_owner)
    args.output_dir.mkdir(parents=True,exist_ok=False);r.write_json_new(args.output_dir/'seed_preflight.json',audit)
    report=run_tests(r.load_experts('cpu'),args.output_dir,args.seed_start)
    if not report['passed']:raise SystemExit(1)
