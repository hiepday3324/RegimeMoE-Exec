"""Small native CPU tests for R1 feasibility; production sources are untouched."""
import copy
import inspect
import time
import unittest
import numpy as np

A=None
INPUTS=None


class Checks(unittest.TestCase):
    def test_01_empty_window_and_own_subtraction(self):
        self.assertEqual(A.reconstruct([],[],15),0.)
        tape=[dict(time=0,side='bid',requested=2,filled=1),dict(time=2,side='ask',requested=4,filled=4)]
        self.assertEqual(A.reconstruct(tape,tape[:1],15),1.)
        self.assertEqual(A.reconstruct(tape,tape[:1],15,'filled'),1.)
        self.assertEqual(A.reconstruct(tape,[],15),1/3)
        # Native inclusive boundary; own order at 0 is included at decision 15.
        self.assertEqual(A.sums(tape,15),(4.,2.))
        self.assertEqual(A.sums(tape,15.1),(4.,0.))

    def test_02_future_filter_and_no_private_label_dependency(self):
        x=[dict(time=16,side='ask',requested=100,filled=100)]
        self.assertEqual(A.reconstruct(x,[],15),0.)
        parameters=list(inspect.signature(A.reconstruct).parameters)
        self.assertEqual(parameters,['anonymous','own','now','kind'])
        self.assertNotIn('direction',inspect.getsource(A.reconstruct))

    def test_03_checkpoint_strict_loading_and_freezing(self):
        for model in INPUTS.models.values():
            self.assertFalse(model.training)
            self.assertTrue(all(not p.requires_grad for p in model.parameters()))
            with A.s.old.isolated_rng():
                other=INPUTS.base.LogisticNormalExpert(67,7)
            other.load_state_dict(model.state_dict(),strict=True)
            bad=dict(model.state_dict());bad.pop(next(iter(bad)))
            with self.assertRaises(RuntimeError):other.load_state_dict(bad,strict=True)
        self.assertEqual(INPUTS.provenance['F_best']['parent_state_sha256'],INPUTS.info['expert_sha256'])
        self.assertEqual(INPUTS.provenance['A_best']['parent_state_sha256'],INPUTS.info['expert_sha256'])

    def test_04_native_parity_all_policies_and_no_rng_observation_changes(self):
        before=A.global_rng();ident=A.identity(INPUTS);cases=[];t0=time.monotonic()
        for i,policy in enumerate(A.POLICIES):
            seed=A.BLOCKS['functional']['start']+i
            plain=A.rollout(INPUTS,policy,seed,False)
            observed=A.rollout(INPUTS,policy,seed,True)
            difference=A.d.first_difference(plain['signature'],observed['signature'])
            self.assertIsNone(difference,str(difference))
            self.assertEqual(len(plain['observations']),observed['episode']['observation_calls'])
            self.assertTrue(all(np.array_equal(a,b) for a,b in zip(plain['observations'],observed['observations'])))
            self.assertEqual(observed['rows'][0]['cumulative_change'],0.)
            self.assertTrue(all(r['external_reconstruction_error']==0 for r in observed['rows']))
            self.assertTrue(all(np.isfinite([r['external_mof'],r['short_drift'],r['cumulative_change']]).all()
                                for r in observed['rows']))
            cases.append(dict(policy=policy,seed=seed,baseline=plain['signature'],instrumented=observed['signature']))
        self.assertEqual(before,A.global_rng());self.assertEqual(ident,A.identity(INPUTS))
        A.write(A.OUT/'verification/tests_v2/native_parity.json',dict(passed=True,cases=cases,seconds=time.monotonic()-t0))

    def test_05_normalizer_schema_not_compatible(self):
        cp=A.calibration_metadata(INPUTS)
        self.assertFalse(cp['r1_normalizer_available']);self.assertFalse(cp['calibration_performed'])
        self.assertEqual(cp['signal_count'],int(INPUTS.info['router_normalizer_state']['count']))
        self.assertNotIn('states',cp['resume_keys']);self.assertNotIn('observations',cp['resume_keys'])
        norm=INPUTS.base.SignalNormalizer()
        norm.load_state_dict(INPUTS.info['router_normalizer_state'],strict=True)
        x=A.torch.tensor([[0.,0.,0.],[.2,.5,1.]])
        out=norm(x)
        self.assertEqual(tuple(out.shape),(2,3));self.assertTrue(A.torch.isfinite(out).all())
        # Shape compatibility proves no feature identity: must be enforced externally.
        self.assertTrue(A.torch.equal(out,(x*norm.signs-norm.mean)/norm.std))

    def test_06_seed_blocks_disjoint_and_reference_action(self):
        x=list(A.BLOCKS.values());self.assertLess(x[0]['start']+x[0]['capacity'],x[1]['start'])
        np.testing.assert_array_equal(A.fixed_action('inactive',None,20,{}),[0,0,0,0,0,0,1])
        action=A.fixed_action('TWAP',None,20,{})
        self.assertEqual(action[0],.1);self.assertAlmostEqual(action.sum(),1.)

    def test_07_returned_observation_and_feature_extraction_nonmutating(self):
        env=INPUTS.base.environment(A.SETTINGS,'strategic',A.BLOCKS['functional']['start']+10,None)
        try:
            monitor=A.Monitor(env);obs,info=env.reset()
            before=obs.copy();log=A.d.digest({k:([A.d.order_record(o) for o in v] if k=='orders' else v) for k,v in vars(env.lob.data).items()});rng=A.d.digest(env.agents['noise_agent'].np_random.bit_generator.state)
            first=A.signals(env,obs,info,monitor,'inactive',A.BLOCKS['functional']['start']+10,'diagnostic_label_only')
            second=A.signals(env,obs,info,monitor,'inactive',A.BLOCKS['functional']['start']+10,'different_offline_label')
            np.testing.assert_array_equal(obs,before)
            self.assertEqual(log,A.d.digest({k:([A.d.order_record(o) for o in v] if k=='orders' else v) for k,v in vars(env.lob.data).items()}))
            self.assertEqual(rng,A.d.digest(env.agents['noise_agent'].np_random.bit_generator.state))
            for key in ('external_mof','short_drift','cumulative_change'):self.assertEqual(first[key],second[key])
        finally:env.close()


def run(module,inputs):
    global A,INPUTS
    A=module;INPUTS=inputs;t0=time.monotonic()
    report=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Checks))
    result=dict(tests=report.testsRun,passed=report.wasSuccessful(),seconds=time.monotonic()-t0,
                failures=[dict(test=str(t),detail=m) for t,m in report.errors+report.failures])
    A.write(A.OUT/'verification/tests_v2/native_test_results.json',result)
    return result
