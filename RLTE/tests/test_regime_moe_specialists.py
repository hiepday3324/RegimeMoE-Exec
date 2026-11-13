"""Tiny real-Flow specialist tests. No G training, BO or 600-update run."""
from __future__ import annotations
import argparse
import ast
import copy
import io
import json
import random
import sys
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import unittest

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from regimemoe.training.legacy import train_regime_moe_specialists as t
from experiments.stationary import evaluate_regime_moe_specialists as e

OUTPUT=None


def equal(case,left,right):
    if isinstance(left,torch.Tensor):case.assertTrue(torch.equal(left,right))
    elif isinstance(left,np.ndarray):np.testing.assert_array_equal(left,right)
    elif isinstance(left,dict):
        case.assertEqual(set(left),set(right))
        for key in left:equal(case,left[key],right[key])
    elif isinstance(left,(list,tuple)):
        case.assertEqual(len(left),len(right))
        for a,b in zip(left,right):equal(case,a,b)
    else:case.assertEqual(left,right)


def invoke(output,stop=None,resume=False):
    argv=['train_regime_moe_specialists.py','--check-pipeline','--device','cpu','--workers','1','--seed','913','--output-dir',str(output)]
    if stop is not None:argv+=['--stop-after-updates',str(stop)]
    if resume:argv+=['--resume']
    log=io.StringIO()
    with patch.object(sys,'argv',argv),redirect_stdout(log):t.main()
    with (OUTPUT/(output.name+('_resume' if resume else '')+'.log')).open('x',encoding='utf-8') as file:file.write(log.getvalue())


def native_stage(pool,expert,config,stage,directory,base):
    args=SimpleNamespace(device='cpu',training_diagnostics=True,max_grad_norm=1.,seed=config['seed'],
        generalist_updates=2,specialist_updates=2,learning_rate=5e-4,specialist_learning_rate=1e-4,
        market='flow',validation_episodes=4,regime_threshold=0.,num_envs=4,validate_every=1,
        stop_at_generalist_update=None,trajectories_per_env=1,regime_max_batches=100)
    cfg=dict(config,runner_sha256=t.hash_file(t.v6.__file__),source_sha256=config['native_source_sha256'],batch_trajectories=4)
    tree=ast.parse(Path(t.v6.__file__).read_text(encoding='utf-8'))
    execute=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='execute')
    wanted={'save','rng','restore','isolated_rng','expert_infer','evaluate','summary','source_unchanged','norm','norm_change','learn','train_stage'}
    nodes=[copy.deepcopy(n) for n in execute.body if isinstance(n,ast.FunctionDef) and n.name in wanted]
    scope=dict(vars(t.v6),torch=torch,np=np,args=args,base=base,device='cpu',config=cfg,config_sha=t.v6.configuration_fingerprint(cfg))
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[])),str(t.v6.__file__),'exec'),scope)
    directory.mkdir(parents=True)
    with redirect_stdout(io.StringIO()):scope['train_stage'](pool,20,stage,expert,directory,config['calibration'],config['generalist_state_sha256'])


class SpecialistTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1);cls.base,cls.g,cls.g_info=t.load_generalist(t.GENERALIST,'cpu');cls.cache={}
    @classmethod
    def smoke(cls,split=False):
        key='split' if split else 'direct'
        if key not in cls.cache:
            path=OUTPUT/key
            if split:invoke(path,1);invoke(path,resume=True)
            else:invoke(path)
            cls.cache[key]=path
        return cls.cache[key]
    def config(self):
        with patch.object(sys,'argv',['train','--check-pipeline','--device','cpu','--workers','1','--seed','913','--output-dir',str(OUTPUT/'unused')]):
            args=t.parse_args()
        return t.create_config(args,self.g_info)
    def test_generalist_strict_frozen_and_independent_clones(self):
        a,b=copy.deepcopy(self.g),copy.deepcopy(self.g)
        self.assertEqual(t.state_hash(a),self.g_info['expert_sha256']);self.assertEqual(t.state_hash(b),self.g_info['expert_sha256'])
        self.assertTrue(all(p.data_ptr()!=q.data_ptr()!=r.data_ptr() for p,q,r in zip(a.parameters(),b.parameters(),self.g.parameters())))
        a.train().requires_grad_(True)
        with torch.no_grad():next(a.parameters()).add_(1)
        self.assertNotEqual(t.state_hash(a),t.state_hash(b));t.original.freeze_check(self.g,self.g_info['expert_sha256'])
        self.assertTrue(all(p.grad is None for p in self.g.parameters()))
    def test_registered_research_budget_and_seed_separation(self):
        with patch.object(sys,'argv',['train','--output-dir',str(OUTPUT/'unused')]):args=t.parse_args()
        self.assertEqual((args.updates_per_expert,args.num_envs,args.trajectories_per_env,args.validation_episodes,args.validate_every),(300,128,10,300,20))
        self.assertEqual(args.learning_rate,1e-4)
        plan=t.seed_plan();self.assertEqual(len(t.check_seed_plan(plan,self.g_info)),8)
        bad=copy.deepcopy(plan);bad['test_favorable']=bad['train_favorable']
        with self.assertRaises(ValueError):t.check_seed_plan(bad,self.g_info)
        self.assertNotEqual(t.seed_plan(smoke=True)['test_favorable'],plan['test_favorable'])
    def test_zero_pressure_is_rejected(self):
        self.assertFalse(t.v6.matches_regime(0.,'favorable',0.));self.assertFalse(t.v6.matches_regime(0.,'adverse',0.))
        self.assertTrue(t.v6.matches_regime(.1,'favorable',0.));self.assertTrue(t.v6.matches_regime(-.1,'adverse',0.))
    def test_rejected_regime_candidates_never_enter_policy_rollout(self):
        class Pool:
            def exchange(self,command,entries):
                self.assertion=command
                return [(slot,np.zeros(67),np.full(3,1. if seed%2==0 else -1.),dict(time=0,volume=20,reward=0))
                        for slot,market,seed,direction in entries]
        seen=[]
        def rollout(pool,infer,jobs,device,collect_states,initial_rows):
            seen.extend(job[1] for job in jobs.values());n=len(jobs)
            return np.zeros((n,67)),np.ones((n,7))/7,np.zeros(n),np.zeros((n,3)),[dict(seed=job[1],market='flow') for job in jobs.values()]
        cal=dict(mean=[0.,0.,0.],std=[1.,1.,1.])
        with patch.object(t.v6,'rollout_jobs',side_effect=rollout):
            data,cursor=t.v6.regime_training_rollout(Pool(),None,'flow','favorable',3,800000000,0,cal,0.,'cpu',chunk_size=4)
        self.assertEqual(len(seen),3);self.assertTrue(all(seed%2==0 for seed in seen));self.assertEqual(cursor,8)
    def test_real_regime_filtering_counts_and_fixed_std(self):
        directory=self.smoke();config=t.read_json(directory/'run_config.json')['config']
        for stage in t.REGIMES:
            cp=torch.load(directory/stage/'training_resume.pt',weights_only=True)
            self.assertEqual(cp['payload_sha256'],t.tree_hash({k:v for k,v in cp.items() if k!='payload_sha256'}))
            self.assertEqual(cp['state']['episodes'],8);self.assertEqual(cp['state']['updates'],2)
            self.assertEqual([row['action_std'] for row in cp['state']['history']],[t.STD,t.STD])
            for path in (directory/stage/'regime_batches').glob('*.json'):
                rows=t.read_json(path)['accepted'];self.assertEqual(len(rows),4)
                self.assertTrue(all(t.v6.matches_regime(row['pressure'],stage,0.) for row in rows))
                block=config['seed_plan']['train_'+stage]
                self.assertTrue(all(block['start']<=row['seed']<block['start']+block['capacity'] for row in rows))
            self.assertEqual([row['updates'] for row in cp['state']['validation']],[0,1,2])
            manifest=t.read_json(directory/stage/'validation_seed_manifest.json')
            self.assertEqual(manifest,cp['state']['validation_seed_manifest']);self.assertEqual(len(manifest['seeds']),4)
            train_seeds={row['seed'] for path in (directory/stage/'regime_batches').glob('*.json') for row in t.read_json(path)['accepted']}
            self.assertFalse(train_seeds.intersection(manifest['seeds']))
            for suffix,kind in [('best','validation_best'),('final','final_update')]:
                model,payload=t.load_specialist(directory/stage/(suffix+'_checkpoint.pt'),config,stage,kind,self.base)
                self.assertFalse(model.training);self.assertTrue(all(not p.requires_grad for p in model.parameters()))
                if suffix=='final':self.assertEqual(payload['selected_update'],2)
        t.original.freeze_check(self.g,self.g_info['expert_sha256'])
    def test_exact_resume_weights_optimizers_rng_cursor_history(self):
        direct,split=self.smoke(),self.smoke(True)
        for stage in t.REGIMES:
            a=torch.load(direct/stage/'training_resume.pt',weights_only=True);b=torch.load(split/stage/'training_resume.pt',weights_only=True)
            for key in ('expert','actor_optimizer','critic_optimizer','rng','training_config','provenance'):equal(self,a[key],b[key])
            for key in a['state']:
                if key!='history':equal(self,a['state'][key],b['state'][key])
            def clean(rows):return [{k:v for k,v in r.items() if k!='seconds_per_update'} for r in rows]
            equal(self,clean(a['state']['history']),clean(b['state']['history']))
    def test_native_v6_specialist_two_update_parity_no_g_training(self):
        config=self.config();config['seed_plan']['train_favorable']['start']=20000000+config['seed']
        config['seed_plan']['validation_favorable']['start']=5100000+config['seed']
        pool=t.v6.CpuMarketPool(ROOT,20,1,allowed_market='flow')
        new=OUTPUT/'parity_new';old=OUTPUT/'parity_native'
        try:
            with redirect_stdout(io.StringIO()):t.stage_training(pool,copy.deepcopy(self.g),self.g,self.g_info,config,'favorable',new)
            native_stage(pool,copy.deepcopy(self.g),config,'favorable',old,self.base)
        finally:pool.close()
        a=torch.load(new/'training_resume.pt',weights_only=True)
        # Only our own native-reference smoke artifact needs legacy NumPy pickle.
        b=torch.load(old/'favorable/training_resume.pt',weights_only=False,map_location='cpu')
        for key in ('expert','actor_optimizer','critic_optimizer'):equal(self,a[key],b[key])
        self.assertEqual(a['state']['candidate_cursor'],b['regime_cursor']);self.assertEqual(a['state']['episodes'],b['episodes'])
        equal(self,a['state']['best_state'],b['best_state']);equal(self,a['state']['validation'],b['validation'])
        equal(self,a['rng']['torch'],b['rng']['torch']);equal(self,a['rng']['python'],b['rng']['python'])
        np.testing.assert_array_equal(a['rng']['numpy']['keys'],b['rng']['numpy'][1])
        for first,second in zip(a['state']['history'],b['history']):
            equal(self,{k:v for k,v in first.items() if k!='seconds_per_update'},
                       {k:v for k,v in second.items() if k!='seconds_per_update'})
        t.original.write_json(OUTPUT/'native_v6_parity.json',dict(passed=True,stage='favorable',updates=2,
            g_training_run=False,weights_optimizer_rng_gradients_validation_exact=True))
    def test_resume_nonvalidation_boundary_does_not_add_candidates(self):
        config=self.config();config['validation_every']=20
        pool=t.v6.CpuMarketPool(ROOT,20,1,allowed_market='flow')
        direct,split=OUTPUT/'cadence_direct',OUTPUT/'cadence_split'
        try:
            with redirect_stdout(io.StringIO()):
                t.stage_training(pool,copy.deepcopy(self.g),self.g,self.g_info,config,'favorable',direct)
                with self.assertRaises(t.Stopped):t.stage_training(pool,copy.deepcopy(self.g),self.g,self.g_info,config,'favorable',split,stop_total=1)
                t.stage_training(pool,copy.deepcopy(self.g),self.g,self.g_info,config,'favorable',split)
        finally:pool.close()
        a=torch.load(direct/'training_resume.pt',weights_only=True);b=torch.load(split/'training_resume.pt',weights_only=True)
        self.assertEqual([r['updates'] for r in b['state']['validation']],[0,2])
        for key in ('expert','actor_optimizer','critic_optimizer','rng'):equal(self,a[key],b[key])
    def test_checkpoint_stage_config_optimizer_integrity_rejection(self):
        directory=self.smoke();config=t.read_json(directory/'run_config.json')['config']
        with self.assertRaises(ValueError):t.load_specialist(directory/'favorable/best_checkpoint.pt',config,'adverse','validation_best',self.base)
        with self.assertRaises(ValueError):t.load_specialist(directory/'favorable/best_checkpoint.pt',config,'favorable','final_update',self.base)
        target=OUTPUT/'tamper';target.mkdir()
        cp=torch.load(directory/'favorable/training_resume.pt',weights_only=True)
        cp['actor_optimizer']['param_groups'][0]['lr']=.2;torch.save(cp,target/'training_resume.pt')
        with self.assertRaisesRegex(ValueError,'checksum'):
            t.stage_training(None,copy.deepcopy(self.g),self.g,self.g_info,config,'favorable',target)
    def test_root_resume_rejects_config_and_g_changes(self):
        directory=self.smoke()
        with patch.object(sys,'argv',['train','--check-pipeline','--device','cpu','--workers','2','--seed','913','--output-dir',str(directory),'--resume']):
            with self.assertRaisesRegex(ValueError,'scientific configuration'):t.main()
        bad=copy.deepcopy(self.config());bad['generalist_state_sha256']='0'*64
        with self.assertRaises(ValueError):e.verify_training_run(directory,bad,self.g_info)
    def test_registered_run_detects_loader_source_change(self):
        config = self.config()
        self.assertEqual(config['loader_sha256'], t.hash_file(t.original.__file__))
        real_hash = t.hash_file
        with patch.object(t, 'hash_file', side_effect=lambda path: '0' * 64
                          if str(path) == str(t.original.__file__) else real_hash(path)):
            with self.assertRaisesRegex(ValueError, 'loader changed'):
                t.assert_sources(config, self.g, self.g_info)

    def test_flow_only_router_validation_audit(self):
        audit=t.router_audit();self.assertEqual(audit['markets'],['flow']);self.assertFalse(audit['router_or_bo_executed'])
        pool=t.v6.CpuMarketPool(ROOT,20,1,allowed_market='flow')
        try:
            with self.assertRaises(AssertionError):pool.exchange('start',[(0,'noise',999,None)])
        finally:pool.close()
    def test_independent_specialization_evaluation_smoke(self):
        directory=self.smoke();output=OUTPUT/'specialization_eval'
        report=e.run_evaluation(directory,output,'cpu',1,check_pipeline=True,episodes=4,replicates=200)
        for regime in t.REGIMES:
            self.assertEqual(set(report['scenarios'][regime]),{'G','F_best','A_best','F_final','A_final'})
            for label,summary in report['scenarios'][regime].items():
                self.assertEqual(summary['episodes'],4);self.assertIn('passive_fill_rate_mean',summary)
                self.assertIn('training_routing_mismatch',summary);self.assertIn('market',summary['action_allocations'])
            self.assertIn('F_best_minus_G',report['comparisons'][regime]);self.assertIn('A_best_minus_G',report['comparisons'][regime])
            self.assertIn('F',report['best_vs_final'][regime]);self.assertIn('A',report['best_vs_final'][regime])
        self.assertTrue(t.read_json(output/'complete.json')['passed'])
        with self.assertRaises(ValueError):e.run_evaluation(directory,output,'cpu',1,check_pipeline=True,episodes=4,replicates=200)
    def test_diagnostic_trace_does_not_change_v6_evaluation(self):
        config=self.config();pool=t.v6.CpuMarketPool(ROOT,20,1,allowed_market='flow')
        try:
            jobs=t.selected_jobs(pool,'favorable',4,config['seed_plan']['validation_favorable'],config['calibration'],4)
            plain=t.evaluate_jobs(pool,self.g,jobs,'cpu')
            traced=e.diagnostic_evaluate(pool,self.g,jobs,'cpu','favorable',config['calibration'],self.g_info['router_normalizer_state'])
        finally:pool.close()
        equal(self,plain,[{k:v for k,v in row.items() if k!='routing_mismatch'} for row in traced])
    def test_router_proxy_uses_exact_native_normalizer_arithmetic(self):
        normalizer=self.base.SignalNormalizer();normalizer.load_state_dict(self.g_info['router_normalizer_state'],strict=True)
        raw=np.array([[.1,.2,-.3],[-.05,1.,.001]],dtype=np.float64)
        actual=e.routing_mismatch([dict(raw_signals=row.tolist()) for row in raw],'favorable',self.g_info['regime_calibration'],self.g_info['router_normalizer_state'])
        expected=normalizer(torch.as_tensor(raw,dtype=torch.float32)).numpy()
        self.assertEqual(actual['router_z_mean'],expected.mean(0).tolist())
        self.assertEqual(actual['initial_router_standardized_equal_weight_proxy'],float(expected[0].mean()))
    def test_all_preexisting_artifacts_preserved(self):
        snapshot=t.read_json(OUTPUT.parent/'immutable_before.json')
        for record in snapshot['files']:
            path=ROOT/record['path'].replace('\\','/');self.assertTrue(path.is_file(),str(path));self.assertEqual(t.hash_file(path),record['sha256'],str(path))


def main():
    global OUTPUT
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args();OUTPUT=args.output_dir.resolve()
    if OUTPUT.exists():raise SystemExit('Use a new verification directory.')
    OUTPUT.mkdir(parents=True)
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(SpecialistTests))
    t.original.write_json(OUTPUT/'test_report.json',dict(tests_run=result.testsRun,passed=result.wasSuccessful(),
        failures=[dict(test=str(test),detail=message) for test,message in result.errors+result.failures],
        g_training_run=False,full_fa_training_run=False,router_or_bo_run=False,full_test_run=False))
    if not result.wasSuccessful():raise SystemExit(1)


if __name__=='__main__':main()
