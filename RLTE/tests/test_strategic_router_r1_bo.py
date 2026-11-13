"""Authored Phase2 verification; NOT executed by the implementing agent.

Default suite uses synthetic temporary journals/GP objectives plus real frozen
expert tensor inference when Phase1 is present. It starts no simulator. The
separate --check-pipeline command is the user-invoked native integration test.
"""
from __future__ import annotations

import copy
import inspect
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from regimemoe.routing.r1 import strategic_router_r1_bo as b
from experiments.optimization import optimize_strategic_router_r1 as runner
r=b.r


def unit_config():
    return dict(kind='unit_fixture_not_research',schema=r.SCHEMA_ID,mode='pipeline_check',
        n_trials=4,n_initial=2,top_k=2,bo_seed=0,bo_candidates=16,ei_xi=.01,
        episodes_per_trial=2,confirmation_episodes=3,seed_blocks=b.make_blocks(2500000000,2500010000,2500020000),
        population='Synthetic unit fixtures only; no simulator episodes.',
        frozen_identity={'unit_fixture':True},source_sha256={},bootstrap_replicates=100,bootstrap_seed=41,
        trace_episodes_per_evaluation=2)


def synthetic_rows(seeds,reward):
    return [dict(seed=seed,market='strategic',reward=float(reward+i),native_direction='buy' if i%2 else 'sell',
        steps=3,completion_time=150.,remaining_inventory=0.,passive_fill_share=.1,
        action_market_mean=.2,action_limit_mean=.3,action_inactive_mean=.5,wF_mean=.25,wG_mean=.5,wA_mean=.25)
        for i,seed in enumerate(seeds)]


def fake_evaluator(reward):
    def evaluate(pool,policy,seeds,config,journal):
        rows=synthetic_rows(seeds,reward)
        for row in rows:journal.append(row)
        return rows,[],dict(unit_fixture=True,no_native_execution=True)
    return evaluate


def synthetic_prefix(config,n):
    records=[];state=b.initial_rng(config)
    for i in range(n):
        proposal=b.propose(records,state,config)
        records.append(dict(kind='bo_validation_result',role='bo_validation',trial=i,
            requested_parameters=proposal['requested_parameters'],applied_parameters=proposal['applied_parameters'],
            proposal=proposal,summary={'mean_reward':-float(np.square(np.asarray(proposal['applied_parameters'])-.3).sum())}))
        state=proposal['bo_rng_after']
    return records


class PureAndJournalTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix='r1bo_unit_');self.addCleanup(self.temp.cleanup)
        self.owner=Path(self.temp.name)/'fixture';self.config=unit_config()
        runner.create_owner(self.owner,self.config,dict(audit_schema='unit_fixture_no_real_seed_audit'))
        self.policy=SimpleNamespace(guard=lambda **kwargs:None)

    def commit(self,index=0,reward=2.,records=None):
        records=[] if records is None else records
        state=records[-1]['proposal']['bo_rng_after'] if records else b.initial_rng(self.config)
        proposal=b.propose(records,state,self.config)
        previous=b.result_digest(records[-1]) if records else r.fingerprint(self.config)
        with patch.object(runner,'evaluate_policy',side_effect=fake_evaluator(reward)),patch.object(r,'verify_sources'):
            record=runner.evaluate_once(self.owner,self.config,self.policy,None,self.owner/'trials'/f'trial_{index:04d}',
                dict(kind='bo_validation_result',role='bo_validation',trial=index),proposal['requested_parameters'],proposal,previous)
        return record

    def test_01_full_nine_parameter_bounds(self):
        self.assertEqual(len(b.PARAMETER_NAMES),9)
        for p in (b.LOWER,b.UPPER,r.DEFAULT_PARAMETERS):self.assertEqual(b.validate_parameters(p).shape,(9,))
        for p in ([0.]*9,[1.]*8,[float('nan')]*9,[float('inf')]*9,[-2.01]*3+[1.]*6,[0.]*3+[.049]*6):
            with self.assertRaises(ValueError):b.validate_parameters(p)

    def test_02_default_trial_is_native_and_consumes_no_proposal_rng(self):
        before=b.initial_rng(self.config);proposal=b.propose([],before,self.config)
        self.assertEqual(proposal['requested_parameters'],r.DEFAULT_PARAMETERS)
        self.assertEqual(proposal['origin'],'native_default');self.assertEqual(proposal['bo_rng_after'],before)

    def test_03_uniform_and_GP_proposals_are_reproducible_full9D(self):
        first=synthetic_prefix(self.config,4);second=synthetic_prefix(self.config,4)
        self.assertEqual(first,second)
        self.assertEqual(first[1]['proposal']['origin'],'uniform_initial')
        self.assertEqual(first[2]['proposal']['origin'],'GP_expected_improvement')
        self.assertEqual(len(first[2]['proposal']['fitted_gp']['kernel_log_theta']),11)
        self.assertEqual(len(set(first[1]['requested_parameters'][:3])),3)

    def test_04_resume_prefix_reproduces_next_candidate(self):
        records=synthetic_prefix(self.config,4)
        state=b.replay_proposals(records[:2],self.config)
        self.assertEqual(b.propose(records[:2],state,self.config),records[2]['proposal'])
        corrupted=copy.deepcopy(records);corrupted[1]['proposal']['applied_parameters'][0]+=.01
        with self.assertRaises(ValueError):b.replay_proposals(corrupted,self.config)

    def test_05_controls_and_confirmation_cannot_enter_surrogate(self):
        bad=dict(kind='confirmation_control',role='bo_confirmation',trial=0,summary={'mean_reward':999.})
        with self.assertRaises(ValueError):b.propose([bad],b.initial_rng(self.config),self.config)

    def test_06_seed_roles_and_no_final_test_execution_API(self):
        with self.assertRaises(ValueError):b.make_blocks(400000000,400009999,420000000)
        with self.assertRaises(ValueError):b.role_seeds(self.config,'final_test_reserved')
        a=set(b.role_seeds(self.config,'bo_validation'));c=set(b.role_seeds(self.config,'bo_confirmation'))
        self.assertTrue(a.isdisjoint(c))
        args=runner.parse_args(['--check-pipeline','--output-dir','separate_smoke'])
        self.assertEqual(args.n_trials,4);self.assertEqual(args.episodes_per_trial,8)
        with self.assertRaises(ValueError):runner.parse_args(['--check-pipeline','--output-dir','not_a_private_run'])

    def test_07_real_reward_csv_summary_is_authoritative(self):
        record=self.commit(reward=2.)
        loaded=b.read_trials(self.owner,self.config)
        self.assertEqual(loaded,[record]);self.assertEqual(record['summary']['mean_reward'],2.5)
        self.assertAlmostEqual(record['summary']['std_reward'],np.std([2.,3.],ddof=1))
        self.assertEqual(record['summary']['direction_subsets']['buy']['mean_reward'],3.)

    def test_08_incomplete_attempt_is_not_a_completed_trial(self):
        proposal=b.propose([],b.initial_rng(self.config),self.config)
        def fail(pool,policy,seeds,config,journal):
            journal.append(synthetic_rows(seeds,123.)[0]);raise RuntimeError('intentional unit interruption')
        with patch.object(runner,'evaluate_policy',side_effect=fail),patch.object(r,'verify_sources'):
            with self.assertRaises(RuntimeError):runner.evaluate_once(self.owner,self.config,self.policy,None,
                self.owner/'trials/trial_0000',dict(kind='bo_validation_result',role='bo_validation',trial=0),
                proposal['requested_parameters'],proposal,r.fingerprint(self.config))
        self.assertEqual(b.read_trials(self.owner,self.config),[])
        original=self.owner/'trials/trial_0000/attempt_0000/episodes.csv';old_hash=r.hash_file(original)
        value=self.commit(reward=1.)
        self.assertIn('attempt_0001',value['episode_csv']);self.assertEqual(value['summary']['mean_reward'],1.5)
        self.assertEqual(old_hash,r.hash_file(original))
        self.assertTrue((self.owner/'trials/trial_0000/attempt_0000/error.json').exists())

    def test_09_committed_trial_is_reused_without_evaluation(self):
        value=self.commit()
        with patch.object(runner,'evaluate_policy',side_effect=AssertionError('must not repeat')):
            cached=runner.evaluate_once(self.owner,self.config,self.policy,None,self.owner/'trials/trial_0000',
                dict(kind='bo_validation_result',role='bo_validation',trial=0),value['requested_parameters'],
                value['proposal'],r.fingerprint(self.config))
        self.assertEqual(value,cached)

    def test_10_tampered_rewards_or_rng_snapshots_fail(self):
        value=self.commit();records=[value]
        b.optimizer_snapshot(self.owner,self.config,records);b.validate_snapshots(self.owner,self.config,records)
        data=(self.owner/value['episode_csv']).read_text()
        (self.owner/value['episode_csv']).write_text(data.replace(',2.0,',',9.0,',1))
        with self.assertRaises(ValueError):b.read_trials(self.owner,self.config)

    def test_11_topK_and_confirmation_ties_are_deterministic(self):
        values=[dict(trial=i,summary={'mean_reward':x}) for i,x in enumerate([1.,2.,2.,0.])]
        self.assertEqual([v['trial'] for v in b.top_candidates(values,2)],[1,2])
        self.assertEqual(b.choose_confirmation([values[2],values[1]])['trial'],1)

    def test_12_confirmation_uncertainty_is_paired_and_descriptive(self):
        seeds=[1,2,3];base=synthetic_rows(seeds,0.);higher=synthetic_rows(seeds,1.)
        result=b.paired_comparison(higher,base,100,99)
        self.assertEqual(result['ci95'],[1.,1.]);self.assertEqual(result['win_rate'],1.)
        self.assertIn('selection data',result['caveat'])
        with self.assertRaises(ValueError):b.paired_comparison(higher,list(reversed(base)),100,99)

    def test_13_exclusive_lock_and_existing_manifest_protection(self):
        with b.exclusive_lock(self.owner):
            with self.assertRaises(RuntimeError):
                with b.exclusive_lock(self.owner):pass
        with self.assertRaises(ValueError):r.write_json_new(self.owner/'validation_seed_manifest.json',{})

    def test_14_seed_resume_exception_is_narrow(self):
        first=self.config['seed_blocks']['bo_validation']['start']
        def report(path,role='bo_validation'):
            return dict(candidates={role:dict(overlaps=[dict(source=str(path),evidence_type='executed_episode_reward',
                seed_start=first,seed_end=first,context='seed records')])})
        known=self.owner/'trials/trial_0000/attempt_0000/episodes.csv'
        with patch.object(r.training.audit_tools,'audit_seed_history',return_value=report(known)):
            self.assertFalse(b.audit_seeds(self.config,self.owner)['candidates']['bo_validation']['overlaps'])
        for path in (self.owner/'unexpected.csv',self.owner/'trials/trial_9999/attempt_0000/episodes.csv'):
            with patch.object(r.training.audit_tools,'audit_seed_history',return_value=report(path)):
                with self.assertRaises(r.training.audit_tools.SeedCollisionError):b.audit_seeds(self.config,self.owner)

    def test_15_Phase1_default_restriction_remains_intact(self):
        with self.assertRaises(ValueError):r.R1Policy(None,None,[.1]*9)
        self.assertEqual(list(inspect.signature(b.Phase2Policy.__call__).parameters),['self','observations'])


class FrozenNativeTensorTests(unittest.TestCase):
    """Real existing checkpoints and native MoE tensor math; no env stepping."""
    @classmethod
    def setUpClass(cls):
        cls.phase1=r.ROOT/'regime_market_runs/strategic20_R1_total_phase1'
        if not (cls.phase1/'r1_normalizer.pt').is_file():raise unittest.SkipTest('Completed Phase1 artifacts unavailable.')
        torch.set_num_threads(1);cls.bundle=b.load_inputs(cls.phase1,'cpu')
        with np.load(cls.phase1/'smoke_observations.npz',allow_pickle=False) as data:cls.observations=data['observations'][:8].copy()

    def test_16_actual_native_fused_math_and_frozen_state(self):
        policy=b.Phase2Policy(self.bundle);before={k:r.state_hash(v) for k,v in self.bundle.inputs.experts.items()}
        params=[-1.,.2,1.5,.1,.3,.7,.2,.5,1.8];policy.set_parameters(params)
        action,detail=policy(self.observations)
        self.assertEqual(tuple(policy.model.experts),r.EXPERT_ORDER)
        z=detail['normalized_signals'];native=policy.model.router
        ef=(torch.sigmoid((z-native.theta)/native.tau)*torch.softmax(native.beta,-1)).sum(-1)
        ea=(torch.sigmoid((-z-native.theta)/native.tau)*torch.softmax(native.beta,-1)).sum(-1)
        evidence=torch.stack([ef,1-abs(ef-ea),ea],-1)
        torch.testing.assert_close(detail['weights'],evidence/evidence.sum(-1,keepdim=True),atol=0,rtol=0)
        torch.testing.assert_close(action,(detail['weights'].unsqueeze(-1)*detail['expert_actions']).sum(1),atol=0,rtol=0)
        r.validate_actions(action);policy.guard(files=True)
        self.assertEqual(before,{k:r.state_hash(v) for k,v in self.bundle.inputs.experts.items()})
        self.assertEqual(r.backend()[1].SIGNAL_NAMES,('OBI','MOF','short_term_price_drift'))

    def test_17_strict_selected_roundtrip_without_GP_or_simulation(self):
        with tempfile.TemporaryDirectory(prefix='r1bo_serialization_fixture_') as temp:
            owner=Path(temp)/'smoke_unit_fixture'
            args=runner.parse_args(['--check-pipeline','--output-dir',str(owner),'--n-trials','4','--n-initial','2',
                '--episodes-per-trial','2','--confirmation-episodes','3','--top-k','2','--bo-candidates','8','--bootstrap-replicates','100'])
            config=runner.make_config(args,self.bundle)
            runner.create_owner(owner,config,dict(audit_schema='synthetic_unit_fixture_only'))
            policy=b.Phase2Policy(self.bundle);records=[];state=b.initial_rng(config)
            # Journals below contain explicit synthetic fixtures, never a native
            # performance result; TemporaryDirectory removes them after the test.
            with patch.object(runner,'evaluate_policy',side_effect=fake_evaluator(1.)):
                for i in range(4):
                    proposal=b.propose(records,state,config);policy.set_parameters(proposal['requested_parameters'])
                    value=runner.evaluate_once(owner,config,policy,None,owner/'trials'/f'trial_{i:04d}',
                        dict(kind='bo_validation_result',role='bo_validation',trial=i),proposal['requested_parameters'],proposal,
                        b.result_digest(records[-1]) if records else r.fingerprint(config))
                    records.append(value);state=proposal['bo_rng_after']
                top=b.top_candidates(records,2)
                b.write_sealed(owner/'confirmation_plan.json',dict(config_sha256=r.fingerprint(config),trials=[v['trial'] for v in top],
                    validation_result_sha256=[b.result_digest(v) for v in top],
                    confirmation_manifest_sha256=r.hash_file(owner/'confirmation_seed_manifest.json')))
                controls={};confirmations=[]
                for label in b.CONTROLS:
                    policy.set_control(label)
                    controls[label]=runner.evaluate_once(owner,config,policy,None,owner/'controls'/label,
                        dict(kind='confirmation_control',role='bo_confirmation',control=label),r.DEFAULT_PARAMETERS)
                for rank,value in enumerate(top):
                    policy.set_parameters(value['requested_parameters'])
                    confirmations.append(runner.evaluate_once(owner,config,policy,None,owner/'confirmation'/f'rank_{rank:02d}',
                        dict(kind='confirmation_result',role='bo_confirmation',rank=rank,trial=value['trial']),value['requested_parameters']))
            runner.finish(owner,config,policy,records,confirmations,controls)
            with patch.object(b,'load_inputs',return_value=self.bundle),patch.object(b,'propose',side_effect=AssertionError('No BO replay on deploy load')):
                loaded,metadata=b.load_selected(owner,self.phase1,'cpu')
                self.assertFalse(metadata['final_test_run']);self.assertFalse(metadata['bo_optimized']) # private smoke fixture
                a,_=loaded(self.observations);c,_=policy(self.observations)
                torch.testing.assert_close(a,c,rtol=0,atol=0)
                original=torch.load(owner/'selected_router.pt',map_location='cpu',weights_only=True)
                actual_load=torch.load
                for field in ('schema','frozen_identity','applied_parameters'):
                    bad=copy.deepcopy(original);bad['metadata'][field]='wrong';bad['metadata_sha256']=r.fingerprint(bad['metadata'])
                    def load(path,*args,**kwargs):
                        return bad if Path(path).resolve()==(owner/'selected_router.pt').resolve() else actual_load(path,*args,**kwargs)
                    with patch.object(torch,'load',side_effect=load):
                        with self.assertRaises(ValueError):b.load_selected(owner,self.phase1,'cpu')
            policy.guard(files=True)

    def test_18_normalizer_is_never_refitted(self):
        before=r.state_hash(self.bundle.normalizer)
        with patch.object(type(self.bundle.normalizer),'fit',side_effect=AssertionError('Frozen calibration must not be refitted')):
            policy=b.Phase2Policy(self.bundle)
            policy.set_parameters([1.,-.2,-1.,.2,.3,.4,.6,.7,.8])
            policy(self.observations);policy.guard(files=True)
        self.assertEqual(before,r.state_hash(self.bundle.normalizer))


if __name__=='__main__':unittest.main()
