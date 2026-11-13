"""R2 tests authored for USER execution only. No tests have been run by author.

Default tests use synthetic tensors, a fake pool and temporary artifacts. They
never start native simulator processes or modify research outputs. Small GP
tests fit synthetic data only. Optional real-input guards require opt-in.
"""
from __future__ import annotations

import ast
import contextlib
import copy
import inspect
import io
import json
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.dont_write_bytecode = True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from torch import nn
from regimemoe.routing.r2 import strategic_router_r2 as b
from experiments.optimization import optimize_strategic_router_r2 as runner


class FakeNormalizer(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('mean',torch.tensor([.1,.2,.3]))
        self.register_buffer('std',torch.tensor([.5,1.,2.]))
        self.register_buffer('signs',torch.ones(3))
        self.register_buffer('count',torch.tensor(100))
    def forward(self,raw):return (raw-self.mean)/self.std
    def fit(self,*args,**kwargs):raise AssertionError('Normalizer must never be refitted.')


class FakeExpert(nn.Module):
    def __init__(self,index):
        super().__init__(); self.register_buffer('action',torch.eye(7)[index]); self.variance=.32
        self.observation_dim=67; self.action_dim=7; self.hidden_dim=128
    def sample(self,observations,deterministic):
        if deterministic is not True:raise AssertionError('Stochastic inference prohibited.')
        return self.action.expand(len(observations),-1),None


def fake_frozen(directory):
    normal=FakeNormalizer().eval().requires_grad_(False)
    experts={name:FakeExpert(index).eval().requires_grad_(False) for name,index in zip(b.EXPERT_ORDER,(0,6,1))}
    initial={name:b.r.state_hash(model) for name,model in experts.items()}; nh=b.r.state_hash(normal)
    bundle=SimpleNamespace(inputs=SimpleNamespace(experts=experts,device='cpu'),normalizer=normal,
        identity=dict(experts=initial,normalizer_state_sha256=nh),variance={n:e.variance for n,e in experts.items()})
    class Baseline:
        def guard(self,files=False):
            b.require(b.r.state_hash(normal)==nh,'Synthetic normalizer changed.')
            for name,model in experts.items():
                b.require(not model.training and not any(p.requires_grad for p in model.parameters()),'Synthetic expert not frozen.')
                b.require(b.r.state_hash(model)==initial[name] and model.variance==.32,'Synthetic expert changed.')
        @torch.inference_mode()
        def __call__(self,observations):
            x=torch.as_tensor(observations,dtype=torch.float32); raw=b.r.extract_r1_total(x); z=normal(raw)
            # Actual unchanged R1 class on synthetic inputs; no market creation.
            router=b.r.backend()[1].SoftSymbolicRouter()
            weights,details=router(z)
            actions=torch.stack([experts[n].sample(x,True)[0] for n in b.EXPERT_ORDER],dim=1)
            details.update(weights=weights,expert_actions=actions,raw_signals=raw,normalized_signals=z)
            return b.fuse_actions(weights,actions),details
    return SimpleNamespace(bundle=bundle,baseline=Baseline(),files={},phase1_dir=Path(directory)/'phase1',phase2_dir=Path(directory)/'phase2',
        reference=dict(b.R1_REFERENCE_PIN,phase2_dir=str(Path(directory)/'phase2'),metadata_sha256='synthetic'),
        r1_metadata=dict(requested_parameters=b.r.DEFAULT_PARAMETERS.copy(),applied_parameters=b.r.DEFAULT_PARAMETERS.copy()))


def observations(n=2):
    x=np.zeros((n,67),dtype=np.float32); x[:,63]=np.linspace(-.5,.5,n); x[:,66]=.1
    return x


class FakePool:
    """One-step complete episodes; explicitly not a native-market model."""
    def __init__(self):self.jobs={}; self.starts=0; self.steps=0
    def exchange(self,operation,requests):
        if operation=='start':
            self.starts+=1; result=[]
            for slot,market,seed,forced in requests:
                if market!='strategic' or forced is not None:raise AssertionError('Wrong native job specification.')
                self.jobs[slot]=seed; obs=observations(1)[0]
                result.append((slot,obs,b.r.extract_r1_total(obs),dict(volume=20,time=0)))
            return list(reversed(result))
        if operation=='step':
            self.steps+=1; result=[]
            for slot,action in requests:
                seed=self.jobs[slot]; reward=float(action[0]-action[1]); obs=observations(1)[0]
                info=dict(volume=0,time=15,reward=reward,passive_fill_rate=.5,strategic_direction='buy' if seed%2 else 'sell')
                result.append((slot,obs,reward,True,b.r.extract_r1_total(obs),info))
            return list(reversed(result))
        raise AssertionError('Unexpected fake-pool operation.')


def fixture(directory,variant='gfa'):
    frozen=fake_frozen(directory)
    args=runner.parse_args(['--check-pipeline','--router-variant',variant,'--output-dir',str(Path(directory)/'unit_smoke'),
        '--n-trials','2','--n-initial','2','--top-k','1','--episodes-per-trial','2','--confirmation-episodes','2','--bo-candidates','4'])
    metadata=dict(versions={'synthetic':True},git_commit='fixture')
    with mock.patch.object(b.r,'backend',return_value=(SimpleNamespace(runtime_metadata=lambda:metadata),None)):
        config=runner.build_config(args,frozen)
    owner=args.output_dir.resolve(); owner.mkdir()
    b.legacy.write_sealed(owner/'run_config.json',dict(config=config,config_sha256=b.r.fingerprint(config)))
    audit=dict(audit_schema='synthetic_seed_history',candidates={role:dict(seed_start=block['start'],
        seed_end=block['start']+block['capacity']-1,overlaps=[]) for role,block in config['seed_blocks'].items()},global_history='unverified')
    b.r.write_json_new(owner/'seed_provenance.json',audit)
    b.r.write_json_new(owner/'seed_reservations.json',dict(owner=str(owner),seed_blocks=config['seed_blocks'],schema=config['schema'],
        router_variant=variant,global_history='unverified',final_test_run=False))
    for name,role in b.MANIFESTS.items():b.r.write_json_new(owner/name,b.manifest(config,role))
    return owner,config,frozen


def commit_trial(owner,config,policy,pool,records):
    state=records[-1]['proposal']['bo_rng_after'] if records else b.initial_rng(config)
    proposal=b.propose(records,state,config); policy.set_parameters(proposal['evaluation']['requested_parameters']); index=len(records)
    previous=b.r.fingerprint(records[-1]) if records else b.r.fingerprint(config)
    with contextlib.redirect_stdout(io.StringIO()):
        result=runner.evaluate_once(owner,config,policy,pool,owner/'trials'/f'trial_{index:04d}',
            dict(kind='r2_bo_validation_result',role='bo_validation',trial=index),proposal['evaluation'],proposal,previous)
    return result


class RouterMathTests(unittest.TestCase):
    def test_01_exact_feature_order_units_batch_and_no_mutation(self):
        x=observations(); x[:,0]=.1; x[:,3]=.25; before=x.copy(); rng=copy.deepcopy(np.random.get_state())
        raw=b.r.extract_r1_total(x)
        np.testing.assert_allclose(raw,np.stack((x[:,63],10*x[:,66],10*x[:,3]),axis=-1))
        np.testing.assert_array_equal(x,before); np.testing.assert_array_equal(np.random.get_state()[1],rng[1])
        np.testing.assert_allclose(b.r.extract_r1_total(torch.tensor(x)).numpy(),raw)

    def test_02_nine_parameter_names_and_bounds(self):
        spec=b.parameter_spec('gfa'); self.assertEqual(spec['names'],['b_F','b_A','u_F1','u_F2','u_F3','u_A1','u_A2','u_A3','T'])
        self.assertEqual(len(b.validate_parameters(spec['lower'])),9); self.assertEqual(len(b.validate_parameters(spec['upper'])),9)
        for p in ([0.]*8,[0.]*10,[0.]*8+[0.],[5.,0.]+[0.]*6+[1.],[0.]*8+[float('nan')]):
            with self.assertRaises(ValueError):b.validate_parameters(p)

    def test_03_reference_logit_and_neutral_weights(self):
        router=b.IndependentExpertScoringRouter(); weights,details=router(torch.tensor([[1.,2.,-3.],[0.,0.,0.]]))
        torch.testing.assert_close(details['logits'][:,1],torch.zeros(2,dtype=torch.float64),atol=0,rtol=0)
        torch.testing.assert_close(weights,torch.full((2,3),1/3)); torch.testing.assert_close(weights.sum(1),torch.ones(2))

    def test_04_f_can_dominate_g(self):
        router=b.IndependentExpertScoringRouter(); router.set_parameters([4.,-4.]+[0.]*6+[.25])
        weights,_=router(torch.zeros(1,3)); self.assertGreater(weights[0,0].item(),.999); self.assertGreater(weights[0,0],weights[0,1])

    def test_05_a_can_dominate_g(self):
        router=b.IndependentExpertScoringRouter(); router.set_parameters([-4.,4.]+[0.]*6+[.25])
        weights,_=router(torch.zeros(1,3)); self.assertGreater(weights[0,2].item(),.999)

    def test_06_g_can_dominate_without_quotas(self):
        router=b.IndependentExpertScoringRouter(); router.set_parameters([-4.,-4.]+[0.]*6+[.25])
        weights,_=router(torch.zeros(1,3)); self.assertGreater(weights[0,1].item(),.999)

    def test_07_stable_large_finite_features_and_temperature(self):
        router=b.IndependentExpertScoringRouter(); router.set_parameters([4.,-4.,3.,-3.,3.,-3.,3.,-3.,.25])
        weights,details=router(torch.tensor([[1e30,-1e30,1e30]]))
        self.assertTrue(torch.isfinite(weights).all()); self.assertTrue(torch.isfinite(details['logits']).all())
        torch.testing.assert_close(weights.sum(1),torch.ones(1))

    def test_08_scale_equivalent_logits_and_weights(self):
        p=np.array([.5,-.25,.5,-.5,.25,-.5,.25,.5,1.]); q=p*2
        x=torch.tensor([[1.,-1.,2.],[-2.,0.,1.]])
        router=b.IndependentExpertScoringRouter(); router.set_parameters(p); w1,d1=router(x)
        router.set_parameters(q); w2,d2=router(x)
        torch.testing.assert_close(w1,w2,atol=0,rtol=0); torch.testing.assert_close(d1['logits'],d2['logits'],atol=0,rtol=0)
        self.assertTrue(b.parameter_spec('gfa')['scale_redundancy'])

    def test_09_ga_is_four_parameters_sigmoid_and_f_zero(self):
        router=b.IndependentExpertScoringRouter('ga'); router.set_parameters([1.,.5,-.5,.25]); z=torch.tensor([[0.,0.,0.],[1.,2.,3.]])
        w,d=router(z); expected=torch.sigmoid(1.+z@torch.tensor([.5,-.5,.25]))
        self.assertEqual(len(router.parameter_vector()),4); torch.testing.assert_close(w[:,0],torch.zeros(2),atol=0,rtol=0)
        torch.testing.assert_close(w[:,2],expected); torch.testing.assert_close(w[:,1],1-expected)
        self.assertTrue((d['logits'][:,0]==0).all()); self.assertEqual(b.parameter_spec('ga')['fixed_temperature'],1.)
        with self.assertRaises(ValueError):b.validate_parameters([0.]*8+[1.],'ga')

    def test_10_numpy_replica_matches_torch(self):
        z=np.array([[1.,2.,3.],[-1.,-.2,.3]],dtype=np.float32)
        for variant in ('gfa','ga'):
            p=b.parameter_spec(variant)['upper']; router=b.IndependentExpertScoringRouter(variant); router.set_parameters(p)
            w,d=router(torch.tensor(z)); expected,scores,logits=b.numpy_routing(z,b.applied_parameters(p,variant),variant)
            np.testing.assert_allclose(w.numpy(),expected,atol=1e-7); np.testing.assert_allclose(d['scores'].numpy(),scores,atol=1e-12)
            np.testing.assert_allclose(d['logits'].numpy(),logits,atol=1e-12)


class PolicyTests(unittest.TestCase):
    def test_11_frozen_normalizer_and_exact_fga_continuous_fusion(self):
        with tempfile.TemporaryDirectory() as directory:
            frozen=fake_frozen(directory); policy=b.R2Policy(frozen); x=observations(); action,details=policy(x)
            self.assertIs(policy.normalizer,frozen.bundle.normalizer)
            self.assertEqual(list(policy.experts),list(b.EXPERT_ORDER))
            torch.testing.assert_close(action,(details['weights'].unsqueeze(-1)*details['expert_actions']).sum(1),atol=0,rtol=0)
            torch.testing.assert_close(action.sum(1),torch.ones(2)); self.assertFalse(action.requires_grad); policy.guard(files=True)
            self.assertGreater(action[0,0].item(),0); self.assertGreater(action[0,1].item(),0); self.assertGreater(action[0,6].item(),0)

    def test_12_no_direction_reward_or_info_input_and_no_r1_router(self):
        self.assertEqual(list(inspect.signature(b.R2Policy.forward).parameters),['self','observations'])
        source=inspect.getsource(b.R2Policy.forward)
        for forbidden in ('strategic_direction','native_direction','reward','info[','SoftSymbolicRouter','rounded_lots'):
            self.assertNotIn(forbidden,source)
        with tempfile.TemporaryDirectory() as directory:
            policy=b.R2Policy(fake_frozen(directory))
            with self.assertRaises(TypeError):policy(observations(),native_direction='buy')

    def test_13_experts_and_normalizer_unchanged_across_candidates(self):
        with tempfile.TemporaryDirectory() as directory:
            frozen=fake_frozen(directory); policy=b.R2Policy(frozen)
            before={n:b.r.state_hash(e) for n,e in policy.experts.items()}; normal=b.r.state_hash(policy.normalizer)
            for p in (b.parameter_spec('gfa')['lower'],b.parameter_spec('gfa')['upper']):policy.set_parameters(p); policy(observations()); policy.guard()
            self.assertEqual(before,{n:b.r.state_hash(e) for n,e in policy.experts.items()}); self.assertEqual(normal,b.r.state_hash(policy.normalizer))

    def test_14_normalizer_or_expert_mutation_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            policy=b.R2Policy(fake_frozen(directory)); policy.normalizer.mean[0]+=1
            with self.assertRaises(ValueError):policy(observations())
        with tempfile.TemporaryDirectory() as directory:
            policy=b.R2Policy(fake_frozen(directory)); policy.experts['adverse'].action.zero_()
            with self.assertRaises(ValueError):policy.guard()

    def test_15_unapproved_router_mutation_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            policy=b.R2Policy(fake_frozen(directory)); policy.router.psi[0]+=1
            with self.assertRaises(ValueError):policy(observations())

    def test_16_r1_default_only_restriction_and_math_unchanged(self):
        with self.assertRaisesRegex(ValueError,'Phase1'):b.r.R1Policy(None,None,[1.]*9)
        native=b.r.backend()[1].SoftSymbolicRouter(); z=torch.tensor([[.5,-.2,.1]])
        weights,details=native(z); ef,eg,ea=details['evidence'][0]
        torch.testing.assert_close(eg,1-(ef-ea).abs()); torch.testing.assert_close(weights.sum(1),torch.ones(1))

    def test_16b_ga_policy_f_weight_zero_in_actual_fusion(self):
        with tempfile.TemporaryDirectory() as directory:
            policy=b.R2Policy(fake_frozen(directory),'ga'); action,details=policy(observations())
            torch.testing.assert_close(details['weights'][:,0],torch.zeros(2),atol=0,rtol=0)
            torch.testing.assert_close(action[:,0],torch.zeros(2),atol=0,rtol=0)
            torch.testing.assert_close(action[:,1],torch.full((2,),.5)); torch.testing.assert_close(action[:,6],torch.full((2,),.5))
            self.assertEqual(len(policy.router.parameter_vector()),4); policy.guard()


class BOAndSeedTests(unittest.TestCase):
    def test_17_neutral_trial_zero_and_initial_rng_not_consumed(self):
        cfg=dict(router_variant='gfa',bo_seed=0,n_initial=16,bo_candidates=4,ei_xi=.01,gp_alpha=1e-6,schema=b.parameter_spec('gfa')['schema'])
        state=b.initial_rng(cfg); proposal=b.propose([],state,cfg)
        self.assertEqual(proposal['evaluation']['requested_parameters'],b.parameter_spec('gfa')['neutral'])
        self.assertEqual(state,proposal['bo_rng_after'])

    def test_18_gp_proposal_and_replay_deterministic(self):
        for variant in ('gfa','ga'):
            cfg=dict(router_variant=variant,bo_seed=3,n_initial=2,bo_candidates=8,ei_xi=.01,gp_alpha=1e-6,schema=b.parameter_spec(variant)['schema'])
            records=[]; state=b.initial_rng(cfg)
            for index in range(2):
                proposal=b.propose(records,state,cfg)
                records.append(dict(kind='r2_bo_validation_result',role='bo_validation',trial=index,evaluation=proposal['evaluation'],proposal=proposal,summary=dict(mean_reward=float(index))))
                state=proposal['bo_rng_after']
            first=b.propose(records,state,cfg); replay=b.replay_proposals(records,cfg); second=b.propose(records,replay,cfg)
            self.assertEqual(first,second); self.assertEqual(first['origin'],'GP_expected_improvement')

    def test_19_controls_and_old_r1_trials_excluded_from_gp(self):
        cfg=dict(router_variant='gfa',bo_seed=0,n_initial=16,bo_candidates=4,ei_xi=.01,gp_alpha=1e-6,schema=b.parameter_spec('gfa')['schema'])
        for kind in ('confirmation_result','r2_confirmation_control','bo_validation_result'):
            with self.assertRaises(ValueError):b.propose([dict(kind=kind,role='bo_validation',trial=0)],b.initial_rng(cfg),cfg)

    def test_20_separate_capacity_roles_and_final_nonexecution(self):
        blocks=b.make_blocks(430000000,440000000,450000000)
        self.assertTrue(all(v['capacity']==10000 for v in blocks.values()))
        with self.assertRaises(ValueError):b.make_blocks(430000000,430000001,450000000)
        with self.assertRaises(ValueError):b.make_blocks(400000000,440000000,450000000)
        with self.assertRaises(ValueError):b.role_seeds(dict(seed_blocks=blocks),'final_test_reserved')
        gfa=runner.parse_args(['--run-optimization','--output-dir','unused_gfa'])
        ga=runner.parse_args(['--run-optimization','--router-variant','ga','--output-dir','unused_ga'])
        self.assertEqual((gfa.n_trials,gfa.n_initial,gfa.top_k),(96,16,5)); self.assertEqual((ga.n_trials,ga.n_initial,ga.top_k),(32,8,3))
        self.assertEqual((gfa.validation_seed_start,ga.validation_seed_start),(430000000,460000000))

    def test_20b_collector_rejects_final_seeds_before_inference_or_pool(self):
        cfg=dict(seed_blocks=b.make_blocks(430000000,440000000,450000000),episodes_per_trial=2,confirmation_episodes=2)
        pool=mock.Mock(); policy=mock.Mock()
        with self.assertRaises(ValueError):runner.evaluate_policy(pool,policy,[450000000,450000001],cfg,None,'forbidden')
        pool.exchange.assert_not_called(); policy.assert_not_called(); policy.guard.assert_not_called()

    def test_21_collision_fails_and_unknown_same_owner_evidence_not_bypassed(self):
        report=dict(candidates={'bo_validation':dict(overlaps=[dict(source=str(b.ROOT/'other/episodes.csv'),evidence_type='executed_episode_reward',
            seed_start=430000000,seed_end=430000010,context='csv')])})
        cfg=dict(seed_blocks=b.make_blocks(430000000,440000000,450000000),episodes_per_trial=256,confirmation_episodes=512,n_trials=96,top_k=5)
        with mock.patch.object(b.r.training.audit_tools,'audit_seed_history',return_value=report):
            with self.assertRaises(b.r.training.audit_tools.SeedCollisionError):b.seed_preflight(cfg)

    def test_21b_only_known_resume_paths_are_exempted(self):
        with tempfile.TemporaryDirectory() as directory:
            owner=Path(directory).resolve(); blocks=b.make_blocks(430000000,440000000,450000000)
            cfg=dict(seed_blocks=blocks,episodes_per_trial=256,confirmation_episodes=512,n_trials=96,top_k=5)
            def report(relative):
                return dict(candidates={role:dict(overlaps=[dict(source=str(owner/relative),evidence_type='executed_episode_reward',
                    seed_start=430000000,seed_end=430000010,context='csv')] if role=='bo_validation' else []) for role in blocks})
            with mock.patch.object(b.r.training.audit_tools,'audit_seed_history',return_value=report('trials/trial_0000/attempt_0000/episodes.csv')):
                clean=b.seed_preflight(cfg,owner); self.assertEqual(len(clean['accepted_same_run_evidence']),1)
            with mock.patch.object(b.r.training.audit_tools,'audit_seed_history',return_value=report('unknown/episodes.csv')):
                with self.assertRaises(b.r.training.audit_tools.SeedCollisionError):b.seed_preflight(cfg,owner)

    def test_22_pairing_by_seed_and_direction_fail_closed(self):
        rows=[dict(seed=11,market='strategic',native_direction='buy',reward=1.,steps=1,completion_time=15.,remaining_inventory=0.,
            passive_fill_share=.5,action_market_mean=1.,action_limit_mean=0.,action_inactive_mean=0.,wF_mean=0.,wG_mean=1.,wA_mean=0.),
            dict(seed=12,market='strategic',native_direction='sell',reward=2.,steps=1,completion_time=15.,remaining_inventory=0.,
            passive_fill_share=.5,action_market_mean=1.,action_limit_mean=0.,action_inactive_mean=0.,wF_mean=0.,wG_mean=1.,wA_mean=0.)]
        joined=b.aligned_rows({'G':rows,'R2':rows[::-1]},[11,12]); self.assertEqual(joined['R2'][0]['seed'],11)
        bad=copy.deepcopy(rows); bad[0]['native_direction']='sell'
        with self.assertRaises(ValueError):b.aligned_rows({'G':rows,'R2':bad},[11,12])


class JournalingTests(unittest.TestCase):
    def test_22b_changed_source_hash_rejected_without_editing_real_source(self):
        with tempfile.TemporaryDirectory() as directory:
            _,cfg,_=fixture(directory); changed=copy.deepcopy(cfg)
            changed['source_sha256']['strategic_router_r2.py']='0'*64
            with self.assertRaises(ValueError):b.source_and_config_check(changed)

    def test_22c_wrong_r1_checkpoint_pin_fails_before_tensor_loader(self):
        with tempfile.TemporaryDirectory() as directory:
            with (
                mock.patch.object(b.legacy,'read_sealed',return_value=dict(config_sha256=b.R1_REFERENCE_PIN['config_sha256'])),
                mock.patch.object(b.r,'hash_file',return_value='wrong'),
                mock.patch.object(b.legacy,'load_selected') as loader,
            ):
                with self.assertRaisesRegex(ValueError,'R1 checkpoint'):b.load_frozen_inputs(directory,directory)
            loader.assert_not_called()

    def test_23_incomplete_attempt_excluded_and_resume_candidate_unchanged(self):
        with tempfile.TemporaryDirectory() as directory:
            owner,cfg,frozen=fixture(directory); policy=b.R2Policy(frozen); records=[]
            proposal=b.propose([],b.initial_rng(cfg),cfg); parent=owner/'trials/trial_0000'; interrupted=parent/'attempt_0000'
            interrupted.mkdir(parents=True)
            expected=dict(kind='r2_bo_validation_result',role='bo_validation',trial=0,manifest_sha256=b.r.hash_file(owner/'validation_seed_manifest.json'),previous_result_sha256=b.r.fingerprint(cfg))
            spec=dict(descriptor=expected,config_sha256=b.r.fingerprint(cfg),frozen_identity=cfg['frozen_identity'],r1_reference=cfg['r1_reference'],evaluation=proposal['evaluation'],proposal=proposal)
            b.legacy.write_sealed(interrupted/'proposal.json',spec)
            self.assertEqual(b.read_trials(owner,cfg),[])
            result=commit_trial(owner,cfg,policy,FakePool(),records)
            self.assertIn('attempt_0001',result['episode_csv']); self.assertTrue((interrupted/'proposal.json').exists())
            loaded=b.read_trials(owner,cfg); self.assertEqual(len(loaded),1)
            self.assertEqual(b.replay_proposals(loaded,cfg),proposal['bo_rng_after'])

    def test_24_committed_trial_reused_without_pool_calls(self):
        with tempfile.TemporaryDirectory() as directory:
            owner,cfg,frozen=fixture(directory); policy=b.R2Policy(frozen); pool=FakePool()
            result=commit_trial(owner,cfg,policy,pool,[]); prior=(pool.starts,pool.steps)
            again=commit_trial(owner,cfg,policy,pool,[])
            self.assertEqual(result,again); self.assertEqual(prior,(pool.starts,pool.steps))

    def test_25_modified_committed_rewards_and_snapshot_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            owner,cfg,frozen=fixture(directory); result=commit_trial(owner,cfg,b.R2Policy(frozen),FakePool(),[])
            b.optimizer_snapshot(owner,cfg,[result]); file=owner/'optimizer_state/state_0001.json'
            data=b.legacy.read_sealed(file); data['completed_trials']=0
            file.write_text(json.dumps(b.legacy.sealed(data)),encoding='utf-8')
            with self.assertRaises(ValueError):b.validate_snapshots(owner,cfg,[result])
            rewards=owner/result['episode_csv']; rewards.write_text(rewards.read_text()+'bad row\n')
            with self.assertRaises(ValueError):b.read_trials(owner,cfg)

    def test_26_all_decision_entropy_argmax_scores_and_lots_are_saved(self):
        with tempfile.TemporaryDirectory() as directory:
            owner,cfg,frozen=fixture(directory); record=commit_trial(owner,cfg,b.R2Policy(frozen),FakePool(),[])
            diagnostic=b.r.read_json(owner/record['routing_diagnostics']); all_stats=diagnostic['all_decisions']
            self.assertEqual(all_stats['decisions'],2); self.assertEqual(all_stats['episodes'],2)
            self.assertAlmostEqual(all_stats['entropy']['mean'],math.log(3),places=6)
            self.assertEqual(all_stats['argmax_tie_fraction'],1.)
            self.assertTrue(all(value==0. for value in all_stats['unique_max_fraction'].values()))
            self.assertIsNotNone(all_stats['scores']); self.assertIsNotNone(all_stats['logits'])
            saved=b.read_decisions(owner/record['decisions_csv']); self.assertTrue(all(sum(v['target_lots'])==20 for v in saved))

    def test_27_resume_rejects_changed_workers_or_bounds(self):
        with tempfile.TemporaryDirectory() as directory:
            owner,cfg,frozen=fixture(directory); changed=copy.deepcopy(cfg); changed['workers']+=1
            with self.assertRaises(ValueError):runner.verify_resume(owner,changed)
            changed=copy.deepcopy(cfg); changed['parameter_spec']['upper'][0]=100.
            with self.assertRaises(ValueError):runner.verify_resume(owner,changed)

    def test_28_strict_selected_roundtrip_and_schema_tampering(self):
        with tempfile.TemporaryDirectory() as directory:
            owner,cfg,frozen=fixture(directory); policy=b.R2Policy(frozen); pool=FakePool(); records=[]
            for _ in range(2):records.append(commit_trial(owner,cfg,policy,pool,records))
            plan=b.confirmation_plan(owner,cfg,records); b.legacy.write_sealed(owner/'confirmation_plan.json',plan)
            controls={}
            with contextlib.redirect_stdout(io.StringIO()):
                for label in b.CONTROLS:
                    if label=='G':acting=b.GeneralistControl(frozen)
                    elif label=='R1_optimized':acting=b.FrozenR1Control(frozen)
                    else:policy.set_parameters(b.parameter_spec('gfa')['neutral']); acting=policy
                    controls[label]=runner.evaluate_once(owner,cfg,acting,pool,owner/'controls'/label,
                        dict(kind='r2_confirmation_control',role='bo_confirmation',control=label),b.evaluation(label,cfg))
                trial=plan['trials'][0]; ev=records[trial]['evaluation']; policy.set_parameters(ev['requested_parameters'])
                confirmations=[runner.evaluate_once(owner,cfg,policy,pool,owner/'confirmation/rank_00',
                    dict(kind='r2_confirmation_result',role='bo_confirmation',rank=0,trial=trial),ev)]
                runner.finish(owner,cfg,policy,records,confirmations,controls,plan)
            with mock.patch.object(b,'load_frozen_inputs',return_value=frozen):
                loaded,metadata=b.load_selected(owner); self.assertEqual(metadata['schema'],cfg['schema']); loaded.guard()
                before=(pool.starts,pool.steps); self.assertEqual(before,(pool.starts,pool.steps))
                payload=torch.load(owner/'selected_router.pt',map_location='cpu',weights_only=True)
                payload['metadata']['schema']=b.r.SCHEMA_ID; payload['metadata_sha256']=b.r.fingerprint(payload['metadata'])
                torch.save(payload,owner/'selected_router.pt') # synthetic temporary artifact only
                done=b.legacy.read_sealed(owner/'complete.json'); done['selected_checkpoint_sha256']=b.r.hash_file(owner/'selected_router.pt')
                (owner/'complete.json').write_text(json.dumps(b.legacy.sealed(done)),encoding='utf-8')
                with self.assertRaises(ValueError):b.load_selected(owner)

    def test_29_bootstrap_pairing_and_worst_tails(self):
        with tempfile.TemporaryDirectory() as directory:
            owner,cfg,frozen=fixture(directory); result=commit_trial(owner,cfg,b.R2Policy(frozen),FakePool(),[])
            rows=b.legacy.read_episode_csv(owner/result['episode_csv'],b.role_seeds(cfg,'bo_validation'))
            for row,seed in zip(rows,b.role_seeds(cfg,'bo_confirmation')):row['seed']=seed
            candidate=copy.deepcopy(rows)
            for row in candidate:row['reward']+=.25
            stats=b.paired_statistics(candidate[::-1],rows,cfg,'fixture'); replay=b.paired_statistics(candidate,rows[::-1],cfg,'fixture')
            self.assertEqual(stats,replay); self.assertEqual(stats['ALL']['ci95'],[.25,.25])
            self.assertEqual(stats['ALL']['mean_difference'],.25); self.assertEqual(stats['ALL']['win_rate'],1.)
            self.assertEqual(stats['ALL']['worst_five_percent_mean'],.25)

    def test_30_preflight_mode_creates_no_owner_or_coordination_lock(self):
        with tempfile.TemporaryDirectory() as directory:
            owner,cfg,frozen=fixture(directory); runs=Path(directory)/'regime_market_runs'; runs.mkdir(); fresh=runs/'preflight_unused'
            args=runner.parse_args(['--preflight-only','--output-dir',str(fresh)])
            audit=dict(candidates={},coverage_gaps=['synthetic_global_gap'])
            with (
                mock.patch.object(b.r,'ROOT',Path(directory)),
                mock.patch.object(b,'load_frozen_inputs',return_value=frozen),
                mock.patch.object(runner,'build_config',return_value=cfg),
                mock.patch.object(b,'seed_preflight',return_value=audit),
                mock.patch.object(b,'allocation_lock') as lock,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                runner.run(args)
            lock.assert_not_called(); self.assertFalse(fresh.exists())


@unittest.skipUnless(os.environ.get('R2_TEST_REAL_INPUTS')=='1','Opt-in: strict real input tensor guards, no native episodes.')
class RealInputTests(unittest.TestCase):
    def test_31_real_pins_normalizer_and_r1_unchanged(self):
        frozen=b.load_frozen_inputs(); policy=b.R2Policy(frozen); before=b.r.state_hash(frozen.baseline.model.router)
        policy.set_parameters(b.parameter_spec('gfa')['upper']); policy.guard(files=True)
        self.assertEqual(before,b.r.state_hash(frozen.baseline.model.router))
        self.assertEqual(b.r.state_hash(policy.normalizer),frozen.bundle.identity['normalizer_state_sha256'])


if __name__=='__main__':unittest.main()
