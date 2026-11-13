"""Native Strategic G -> F/A CPU/CUDA verification; no research training."""
from __future__ import annotations
import argparse
import copy
import io
import json
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from regimemoe.training.strategic20 import strategic_training_common as s

OUTPUT=None


def args(path,device='cpu',resume=False,stop=None):
    return SimpleNamespace(output_dir=path,device=device,workers=1,seed=0,check_pipeline=True,
        resume=resume,stop_after_updates=stop,then_specialists=False,generalist_checkpoint=None)


def load_g_resume(path):return s.safe_load(path/'strategic_lots_20/generalist/training_resume.pt')


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1);cls.base=s.v6.load_backend(ROOT);cls.cache={}
        blocks=s.seed_plan(True)
        audit=s.audit_tools.audit_seed_history([ROOT],blocks,exclude=[OUTPUT.parent])
        s.audit_tools.require_clean_audit(audit)
        s.old.atomic_json(OUTPUT/'smoke_seed_preflight.json',audit)

    @classmethod
    def pipeline(cls,split=False,device='cpu'):
        key=(split,device)
        if key not in cls.cache:
            prefix=('split' if split else 'direct')+'_'+device
            gdir=OUTPUT/(prefix+'_G');fadir=OUTPUT/(prefix+'_FA');log=io.StringIO()
            with redirect_stdout(log):
                if split:
                    s.generalist(args(gdir,device,stop=1),audit=False)
                    checkpoint=s.generalist(args(gdir,device,resume=True),audit=False)
                else:checkpoint=s.generalist(args(gdir,device),audit=False)
                a=args(fadir,device);a.generalist_checkpoint=checkpoint
                if split:
                    a.stop_after_updates=1;s.specialists(a,audit=False)
                    a.resume=True;a.stop_after_updates=None
                s.specialists(a,audit=False)
            with (OUTPUT/(prefix+'.log')).open('x') as stream:stream.write(log.getvalue())
            cls.cache[key]=(gdir,fadir)
        return cls.cache[key]

    def test_01_reference_actual_configs_and_independent_seed_capacities(self):
        c=s.configuration(args(OUTPUT/'unused'),'generalist')
        self.assertEqual((c['generalist_network_init'],c['actor_initialization'],c['generalist_std_schedule']),('rlte-gains','paper','legacy-variance'))
        real=args(OUTPUT/'unused');real.check_pipeline=False
        c=s.configuration(real,'generalist')
        self.assertEqual((c['generalist_updates'],c['num_envs'],c['trajectories_per_env'],c['validation_episodes'],c['validate_every']),(400,128,10,100,20))
        self.assertEqual(c['learning_rate'],5e-4);self.assertEqual(len(s.check_plan(c['seed_plan'])),6)
        bad=copy.deepcopy(c['seed_plan']);bad['train_adverse']=bad['train_favorable']
        with self.assertRaises(ValueError):s.check_plan(bad)

    def test_02_natural_environment_and_direction(self):
        seen=set()
        for seed in range(2100000010,2100000020):
            env=self.base.environment(SimpleNamespace(num_lots=20,terminal_time=150,time_delta=15,drop_feature=None),'strategic',seed,None)
            obs,info=env.reset();seen.add(env.agents['strategic_agent'].direction)
            self.assertIsNone(env.agents['strategic_agent'].forced_direction)
            self.assertEqual(obs.shape,(67,));self.assertEqual(env.action_space.shape,(7,));env.close()
        self.assertEqual(seen,{'buy','sell'})

    def test_03_causal_filter_never_rolls_out_rejected_candidates(self):
        class Pool:
            def exchange(self,command,entries):
                self.assertions=(command,entries)
                assert command=='start' and all(e[-1] is None for e in entries)
                return [(slot,np.zeros(67),np.zeros(3),dict(strategic_direction='buy' if seed%2==0 else 'sell')) for slot,market,seed,direction in entries]
        def rollout(pool,infer,jobs,device,collect_states,initial_rows):
            n=len(jobs);result=[dict(seed=j[1],market='strategic',remaining_volume=0,reward=1.,discounted_return=1.,
                                   strategic_direction='buy' if j[1]%2==0 else 'sell') for j in jobs.values()]
            self.assertEqual(set(jobs),{r[0] for r in initial_rows})
            return np.zeros((n,67)),np.ones((n,7))/7,np.ones(n),np.zeros((n,3)),result
        with patch.object(s.v6,'rollout_jobs',side_effect=rollout):
            for stage,parity in [('favorable',0),('adverse',1)]:
                data,cursor=s.direction_rollout(Pool(),None,'strategic',stage,3,2120000000,0,None,0.,'cpu',chunk_size=4)
                self.assertEqual(len(data[-1]),3);self.assertTrue(all(r['seed']%2==parity for r in data[-1]));self.assertEqual(cursor,8)

    def test_04_fresh_initialization_exact_native_adapter_and_no_flow_parent(self):
        torch.manual_seed(0);a=s.v6.initialize_generalist(self.base,torch,20,'cpu','rlte-gains','paper')
        torch.manual_seed(0);b=s.v6.initialize_generalist(self.base,torch,20,'cpu','rlte-gains','paper')
        self.assertEqual(s.old.state_hash(a),s.old.state_hash(b))
        self.assertNotEqual(s.old.state_hash(a),s.old.read_json(s.REF_FA)['config']['generalist_state_sha256'])
        self.assertTrue(torch.equal(a.actor_mean[-1].bias,torch.full((6,),-1.)))

    def test_05_gradient_kernel_exact_legacy_regression_on_fixed_data(self):
        c=s.configuration(args(OUTPUT/'unused'),'generalist');ns=SimpleNamespace(**c);ns.market='strategic'
        k=s.generalist_kernel(ns,self.base,c)
        original=s.old.learning_kernels(SimpleNamespace(device='cpu',training_diagnostics=True,max_grad_norm=1.))
        torch.manual_seed(7);m=s.v6.initialize_generalist(self.base,torch,20,'cpu','rlte-gains','paper');n=copy.deepcopy(m)
        x=np.random.default_rng(8).normal(size=(16,67)).astype(np.float32)
        with torch.no_grad():actions=m.sample(torch.tensor(x),True)[0].numpy()
        target=np.linspace(-1,1,16,dtype=np.float32)
        optim=lambda model:(torch.optim.Adam(model.actor_mean.parameters(),lr=5e-4,eps=1e-5),torch.optim.Adam(model.critic.parameters(),lr=5e-4,eps=1e-5))
        ao,co=optim(m);bo,do=optim(n)
        left=k.learn(m,ao,co,(x,actions,target));right=original.learn(n,bo,do,(x,actions,target))
        self.assertEqual(s.old.state_hash(m),s.old.state_hash(n));self.assertEqual(left,right)
        self.assertEqual(s.old.tree_hash(ao.state_dict()),s.old.tree_hash(bo.state_dict()))

    def test_06_cpu_native_pipeline_clones_filters_full_episodes(self):
        gdir,fadir=self.pipeline()
        evidence=s.old.read_json(gdir/'initialization.json');self.assertFalse(evidence['flow_weights_loaded'])
        cp_g=load_g_resume(gdir)
        counts={name:sum(row['training_directions'][name] for row in cp_g['history']) for name in ('buy','sell')}
        self.assertEqual(sum(counts.values()),8)
        self.assertEqual(len(list((gdir/'strategic_lots_20/generalist/direction_batches').glob('*.json'))),2)
        base,g,info=s.load_strategic_g(gdir/'strategic_lots_20/generalist_checkpoint.pt',allow_smoke=True)
        initial=s.old.read_json(fadir/'initialization.json')
        self.assertTrue(all(h==info['expert_sha256'] for h in initial['initial_clone_sha256'].values()))
        for stage,direction in [('favorable','buy'),('adverse','sell')]:
            cp=torch.load(fadir/stage/'training_resume.pt',weights_only=True)
            self.assertEqual((cp['state']['updates'],cp['state']['episodes']),(2,8))
            self.assertEqual([r['action_std'] for r in cp['state']['history']],[s.old.STD]*2)
            for path in (fadir/stage/'regime_batches').glob('*.json'):
                record=s.old.read_json(path);self.assertTrue(all(r['direction']==direction and r['steps']>=1 for r in record['accepted']))
                self.assertFalse(any('pressure' in r for r in record['accepted']))
            checkpoint=torch.load(fadir/stage/'best_checkpoint.pt',weights_only=True)
            self.assertEqual(checkpoint['training_config']['market'],'strategic')
            config=s.old.read_json(fadir/'run_config.json')['config']
            for name,selection in [('best','validation_best'),('final','final_update')]:
                loaded,_=s.old.load_specialist(fadir/stage/(name+'_checkpoint.pt'),config,stage,selection,base)
                self.assertFalse(loaded.training)
                self.assertFalse(any(p.requires_grad for p in loaded.parameters()))
        s.guard_parent(s.old.read_json(fadir/'run_config.json')['config'],g,info)

    def test_07_exact_resume_weights_optimizer_rng_and_cursor(self):
        direct,dfa=self.pipeline();split,sfa=self.pipeline(True)
        a,b=load_g_resume(direct),load_g_resume(split)
        for key in ('expert','actor_optimizer','critic_optimizer','rng','updates','episodes','signal_mean','signal_m2'):
            self.assertEqual(s.old.tree_hash(s.encode(a[key])),s.old.tree_hash(s.encode(b[key])),key)
        for stage in s.old.REGIMES:
            a=torch.load(dfa/stage/'training_resume.pt',weights_only=True);b=torch.load(sfa/stage/'training_resume.pt',weights_only=True)
            for key in ('expert','actor_optimizer','critic_optimizer','rng'):
                self.assertEqual(s.old.tree_hash(a[key]),s.old.tree_hash(b[key]),stage+' '+key)
            self.assertEqual(a['state']['candidate_cursor'],b['state']['candidate_cursor'])

    def test_08_resume_config_and_checkpoint_tampering_rejected(self):
        gdir,fadir=self.pipeline()
        a=args(gdir,resume=True);a.workers=2
        with self.assertRaises(ValueError):s.generalist(a,audit=False)
        path=OUTPUT/'codec.pt';s.safe_save(path,dict(a=np.arange(3),optimizer={'x':torch.tensor([1.])}))
        cp=torch.load(path,weights_only=True);cp['payload']['a']['data'][0]=42;torch.save(cp,path)
        with self.assertRaises(ValueError):s.safe_load(path)
        with self.assertRaisesRegex(ValueError,'other-market'):s.load_strategic_g(s.old.GENERALIST)

    def test_09_independent_optimizer_storage(self):
        torch.manual_seed(1);g=s.v6.initialize_generalist(self.base,torch,20,'cpu','rlte-gains','paper')
        f,a=copy.deepcopy(g),copy.deepcopy(g)
        fo=torch.optim.Adam(f.actor_mean.parameters(),lr=1e-4,eps=1e-5)
        ao=torch.optim.Adam(a.actor_mean.parameters(),lr=1e-4,eps=1e-5)
        self.assertIsNot(fo.state,ao.state)
        self.assertTrue(all(p.data_ptr()!=q.data_ptr() for p,q in zip(f.parameters(),a.parameters())))

    def test_10_cuda_native_pipeline(self):
        self.assertTrue(torch.cuda.is_available(),'Mandatory CUDA smoke unavailable')
        self.pipeline(device='cuda')

    def test_11_registered_exploration_horizon(self):
        actual=[np.sqrt(s.v6.variance_at(k,400)) for k in range(400)]
        self.assertEqual(actual[0],1.);self.assertAlmostEqual(actual[-1],np.sqrt(.1))

    def test_12_original_sources_and_artifacts_unchanged(self):
        for item in s.old.read_json(OUTPUT.parent/'immutable_before.json')['files']:
            self.assertEqual(s.old.hash_file(ROOT/item['path']),item['sha256'],item['path'])


def main():
    global OUTPUT
    parser=argparse.ArgumentParser();parser.add_argument('--output-dir',type=Path,required=True)
    a=parser.parse_args();OUTPUT=a.output_dir.resolve();OUTPUT.mkdir(parents=True,exist_ok=False)
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
    s.old.atomic_json(OUTPUT/'test_report.json',dict(audit_schema='strategic_pipeline_tests',passed=result.wasSuccessful(),tests_run=result.testsRun,
        failures=[dict(test=str(t),detail=m) for t,m in result.errors+result.failures],full_research_training=False,router=False,final_test=False))
    if not result.wasSuccessful():raise SystemExit(1)


if __name__=='__main__':main()
