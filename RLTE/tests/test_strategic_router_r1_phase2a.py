"""Synthetic-only Phase2A tests. Authored for user execution, never run by author.

No actual checkpoint, experiment directory, model or simulator is loaded here.
All temporary files belong to unittest's TemporaryDirectory fixtures.
"""
from __future__ import annotations

import ast
import copy
import contextlib
import io
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import analyze_strategic_router_r1_phase2a as a


def row(seed, direction='buy', reward=0., steps=1, weights=(0., 1., 0.)):
    return dict(seed=seed, market='strategic', native_direction=direction,
        reward=float(reward), steps=steps, completion_time=15.*steps,
        remaining_inventory=0., passive_fill_share=.25,
        action_market_mean=.5, action_limit_mean=.25, action_inactive_mean=.25,
        wF_mean=float(weights[0]), wG_mean=float(weights[1]), wA_mean=float(weights[2]))


NORMAL=dict(mean=[.2, .1, .3], std=[.5, 2., 3.], signs=[1., 1., 1.], count=100)
PARAMETERS=[0., 0., 0., .5, .5, .5, .5, .5, .5]


class SeedPairingTests(unittest.TestCase):
    def setUp(self):
        self.seeds=[11, 12, 13]
        self.policies={'G':[row(11, reward=1), row(12, 'sell', 2), row(13, reward=3)],
            'F':[row(13, reward=3.5), row(11, reward=1.5), row(12, 'sell', 2.5)]}

    def test_join_uses_exact_seed_not_csv_row_position(self):
        aligned=a.validate_rows_and_join(self.policies, self.seeds)
        self.assertEqual([v['seed'] for v in aligned['F']], self.seeds)
        np.testing.assert_allclose(np.array([v['reward'] for v in aligned['F']])-
            np.array([v['reward'] for v in aligned['G']]), .5)
        self.assertEqual(self.policies['F'][0]['seed'], 13)

    def test_manifest_order_is_respected(self):
        result=a.validate_rows_and_join(self.policies, [13, 11, 12])
        self.assertEqual([v['seed'] for v in result['G']], [13, 11, 12])

    def test_duplicate_seed_rejected(self):
        self.policies['F'].append(copy.deepcopy(self.policies['F'][0]))
        with self.assertRaisesRegex(ValueError, 'duplicate'):a.validate_rows_and_join(self.policies, self.seeds)

    def test_missing_seed_rejected_without_intersection(self):
        self.policies['F'].pop()
        with self.assertRaisesRegex(ValueError, 'coverage'):a.validate_rows_and_join(self.policies, self.seeds)

    def test_extra_seed_rejected(self):
        self.policies['F'].append(row(14))
        with self.assertRaisesRegex(ValueError, 'coverage'):a.validate_rows_and_join(self.policies, self.seeds)

    def test_duplicate_manifest_seed_rejected(self):
        with self.assertRaisesRegex(ValueError, 'manifest'):a.validate_rows_and_join(self.policies, [11, 11, 12])

    def test_native_direction_mismatch_rejected(self):
        self.policies['F'][1]['native_direction']='sell'
        with self.assertRaisesRegex(ValueError, 'Direction mismatch'):a.validate_rows_and_join(self.policies, self.seeds)

    def test_nonfinite_reward_rejected(self):
        for value in (float('nan'), float('inf'), -float('inf')):
            with self.subTest(value=value):
                bad=copy.deepcopy(self.policies);bad['F'][0]['reward']=value
                with self.assertRaisesRegex(ValueError, 'nonfinite'):a.validate_rows_and_join(bad, self.seeds)

    def test_incomplete_episode_rejected(self):
        for key, value in [('remaining_inventory', 1), ('steps', 0), ('steps', 11), ('completion_time', 151)]:
            with self.subTest(key=key, value=value):
                bad=copy.deepcopy(self.policies);bad['F'][0][key]=value
                with self.assertRaisesRegex(ValueError, 'incomplete'):a.validate_rows_and_join(bad, self.seeds)

    def test_wrong_market_and_unknown_direction_rejected(self):
        for key, value in [('market', 'flow'), ('native_direction', 'unknown')]:
            bad=copy.deepcopy(self.policies);bad['F'][0][key]=value
            with self.assertRaises(ValueError):a.validate_rows_and_join(bad, self.seeds)


class BootstrapTests(unittest.TestCase):
    def test_known_paired_differences(self):
        stats=a.paired_statistics([1,2,3,4,5], [3]*5, 10000, 77)
        self.assertEqual(stats['n'], 5)
        self.assertEqual(stats['mean_difference'], 0.)
        self.assertEqual(stats['median_difference'], 0.)
        self.assertAlmostEqual(stats['std_difference'], math.sqrt(2.5))
        self.assertAlmostEqual(stats['standard_error'], math.sqrt(.5))
        self.assertEqual(stats['win_rate'], .4)
        self.assertEqual(stats['loss_rate'], .4)
        self.assertEqual(stats['tie_rate'], .2)
        self.assertEqual(stats['fraction_worse_than_reference'], .4)
        self.assertEqual(stats['difference_quantiles']['0.5'], 0.)
        self.assertEqual(stats['worst_tail']['mean_difference'], -2.)
        self.assertEqual(stats['worst_tail']['episodes'], 1)

    def test_pairing_preserved_during_bootstrap(self):
        candidate=np.array([0., 1., 100.])
        stats=a.paired_statistics(candidate, candidate-.25, 10000, 42)
        self.assertEqual(stats['ci95'], [.25, .25])
        self.assertEqual(stats['std_difference'], 0.)

    def test_reproducibility_and_no_global_rng_consumption(self):
        before=copy.deepcopy(np.random.get_state())
        first=a.paired_statistics([0.,1.,4.], [2.,1.,0.], 10000, a.derived_seed(123, 'F_G_BUY'))
        second=a.paired_statistics([0.,1.,4.], [2.,1.,0.], 10000, a.derived_seed(123, 'F_G_BUY'))
        self.assertEqual(first, second)
        after=np.random.get_state()
        self.assertEqual(before[0], after[0]);np.testing.assert_array_equal(before[1], after[1])
        self.assertEqual(before[2:], after[2:])
        self.assertNotEqual(a.derived_seed(123, 'F_G_BUY'), a.derived_seed(123, 'A_G_SELL'))

    def test_empty_and_single_episode_explicit(self):
        empty=a.paired_statistics([], [], 10000, 0)
        self.assertEqual(empty['status'], 'unavailable_empty_subset')
        self.assertIsNone(empty['ci95']);self.assertIsNone(empty['mean_difference'])
        single=a.paired_statistics([2.], [1.], 10000, 0)
        self.assertEqual(single['ci95'], [1., 1.])
        self.assertIsNone(single['standard_error'])
        self.assertEqual(single['status'], 'single_episode_degenerate_uncertainty')

    def test_invalid_arrays_and_small_bootstrap_budget_rejected(self):
        for x, y, n in [([1], [1,2], 10000), ([float('nan')], [1], 10000), ([[1]], [[1]], 10000), ([1], [1], 9999)]:
            with self.assertRaises(ValueError):a.paired_statistics(x, y, n, 0)

    def test_explicit_tie_tolerance(self):
        stats=a.paired_statistics([1e-13, 2e-12, -2e-12], [0]*3, 10000, 0, 1e-12)
        self.assertAlmostEqual(stats['win_rate'], 1/3)
        self.assertAlmostEqual(stats['loss_rate'], 1/3)
        self.assertAlmostEqual(stats['tie_rate'], 1/3)


class OracleTests(unittest.TestCase):
    def test_whole_episode_direction_selectors(self):
        rewards=dict(G=[1,2,3,4], F=[10,20,30,40], A=[-1,-2,-3,-4])
        result=a.make_oracles(rewards, ['buy','sell','buy','sell'])
        np.testing.assert_array_equal(result['Oracle_GF'], [10,2,30,4])
        np.testing.assert_array_equal(result['Oracle_GA'], [1,-2,3,-4])
        np.testing.assert_array_equal(result['Oracle_FA'], [10,-2,30,-4])
        self.assertEqual(set(result), {'Oracle_GF','Oracle_GA','Oracle_FA'})

    def test_direction_oracle_is_not_reward_maximum_or_universal_bound(self):
        result=a.make_oracles(dict(G=[10,10], F=[0,20], A=[20,0]), ['buy','sell'])
        np.testing.assert_array_equal(result['Oracle_FA'], [0,0])
        self.assertLess(float(result['Oracle_FA'].mean()), 10.)

    def test_oracle_rejects_unknown_direction_or_unaligned_rewards(self):
        with self.assertRaises(ValueError):a.make_oracles(dict(G=[1], F=[2], A=[3]), ['other'])
        with self.assertRaises(ValueError):a.make_oracles(dict(G=[1], F=[2,3], A=[3]), ['buy'])

    def test_synthetic_full_analysis_exports_aliases_tails_and_subgroup_sizes(self):
        rewards={'G':[5.,-2.], 'F':[6.,-4.], 'A':[1.,0.], 'R1_default':[4.,-1.], 'R1_optimized':[5.1,-2.]}
        context=dict(seeds=[11,12], rows={policy:[row(11,'buy',values[0]),row(12,'sell',values[1])]
            for policy,values in rewards.items()},metadata=dict(applied_parameters=PARAMETERS),normalizer=NORMAL,trace_rows=[])
        result=a.analyze_verified(context,10000,20261103,1e-12)
        self.assertEqual(result['comparisons']['F_minus_G__BUY']['n'],1)
        self.assertEqual(result['comparisons']['A_minus_G__SELL']['mean_difference'],2.)
        self.assertEqual(result['comparisons']['Oracle_FA_minus_G__ALL']['mean_difference'],1.5)
        self.assertEqual(result['oracle_aliases'],{'Oracle_GFA':'Oracle_FA'})
        self.assertEqual(len(result['episode_panel']),2)
        self.assertEqual(result['episode_panel'][1]['Oracle_FA'],0.)
        self.assertTrue(all(v['native_direction'] in ('buy','sell') for v in result['worst_episodes']))
        self.assertTrue(all(v['status']=='unavailable_empty_subset' for v in result['trace_summary']))


class SignalAndUtilizationTests(unittest.TestCase):
    def test_raw_threshold_units_and_nonzero_standardized_reset(self):
        rows, bounds=a.signal_activation(PARAMETERS, NORMAL)
        self.assertEqual([v['signal'] for v in rows], list(a.SIGNALS))
        self.assertAlmostEqual(rows[0]['favorable_raw_midpoint'], .45)
        self.assertAlmostEqual(rows[0]['adverse_raw_midpoint'], -.05)
        self.assertAlmostEqual(rows[0]['raw_temperature'], .25)
        self.assertAlmostEqual(rows[2]['standardized_raw_zero'], -.1)
        self.assertEqual(bounds['native_total_MOF_support'], [-1.,1.])

    def test_symbolic_memberships_evidence_and_simplex(self):
        details=a.symbolic_details(np.zeros((2,3)), PARAMETERS)
        np.testing.assert_allclose(details['alpha'], [1/3]*3)
        np.testing.assert_allclose(details['favorable'], 1/(1+math.e))
        np.testing.assert_allclose(details['adverse'], details['favorable'])
        np.testing.assert_allclose(details['evidence'][:,1], 1.)
        np.testing.assert_allclose(details['weights'].sum(-1), 1.)
        self.assertTrue((details['weights']>=0).all())

    def test_analytic_mof_bounds_hold_for_domain_grid(self):
        p=[1.5,-1.,-1.5,1.7,1.2,1.7,.08,.8,.37]
        _, bounds=a.signal_activation(p, NORMAL)
        raw=np.array([[m,d,c] for m in (-1.,0.,1.) for d in (-100.,0.,100.) for c in (-100.,0.,100.)])
        weights=a.symbolic_details((raw-NORMAL['mean'])/NORMAL['std'], p)['weights']
        self.assertLessEqual(float(weights[:,0].max()), bounds['F_weight_upper_bound']+1e-12)
        self.assertLessEqual(float(weights[:,2].max()), bounds['A_weight_upper_bound']+1e-12)

    def test_r0_or_wrong_sign_contract_rejected(self):
        bad=copy.deepcopy(NORMAL);bad['signs']=[-1.,1.,1.]
        with self.assertRaises(ValueError):a.signal_activation(PARAMETERS, bad)

    def test_episode_vs_decision_weighting(self):
        stats=a.weighted_episode_utilization([row(11, steps=1, weights=(1.,0.,0.)), row(12, 'sell', steps=3, weights=(0.,1.,0.))])
        np.testing.assert_allclose(stats['episode_weighted_mean'], [.5,.5,0.])
        np.testing.assert_allclose(stats['decision_weighted_mean'], [.25,.75,0.])
        self.assertEqual(stats['decisions'], 4)
        self.assertIn('NOT a decision-level', stats['episode_mean_argmax_tie_rule'])

    def test_invalid_weight_simplex_rejected(self):
        with self.assertRaisesRegex(ValueError, 'simplex'):a.weighted_episode_utilization([row(11, weights=(1.,1.,0.))])

    @staticmethod
    def aggregate_fixture():
        normal=dict(mean=[0.,0.,0.], std=[1.,1.,1.], signs=[1.,1.,1.])
        decisions=[dict(seed=11,time=0.,direction='buy',w=[.2,.7,.1],raw=[.2,1.,0.]),
            dict(seed=11,time=15.,direction='buy',w=[.1,.8,.1],raw=[.4,2.,1.]),
            dict(seed=12,time=0.,direction='sell',w=[0.,.2,.8],raw=[-.2,-1.,0.])]
        def describe(group):
            w=np.array([v['w'] for v in group]);raw=np.array([v['raw'] for v in group])
            return dict(decisions=len(group), weights_mean=w.mean(0).tolist(), weights_std=w.std(0).tolist(),
                weights_quantiles=np.quantile(w,[.05,.5,.95],axis=0).tolist(), collapse_fraction=float((w.max(1)>=.9).mean()),
                raw_signal_mean=raw.mean(0).tolist(), raw_signal_std=raw.std(0).tolist(),
                normalized_signal_mean=raw.mean(0).tolist(), normalized_signal_std=raw.std(0).tolist())
        diag=dict(expert_order=['favorable','generalist','adverse'],feature_names=list(a.SIGNALS),
            all_decisions=describe(decisions),
            by_native_direction={d:describe([v for v in decisions if v['direction']==d]) for d in ('buy','sell')},
            by_decision_time={str(t):describe([v for v in decisions if v['time']==t]) for t in (0.,15.)})
        rows=[row(11,steps=2,weights=(.15,.75,.1)),row(12,'sell',weights=(0.,.2,.8))]
        return diag,rows,normal

    def test_saved_aggregate_consistency_and_unavailable_full_entropy(self):
        diag, rows, normal=self.aggregate_fixture()
        stats=a.verify_routing_aggregates(diag, rows, normal, .9)
        self.assertEqual(stats['ALL']['decisions'], 3)
        self.assertIsNone(stats['ALL']['full_decision_entropy'])
        self.assertIsNone(stats['ALL']['full_decision_argmax_fractions'])
        np.testing.assert_allclose(stats['ALL']['decision_weighted_mean'], [.1,1.7/3,1/3])

    def test_aggregate_tampering_rejected(self):
        for field in ('decisions', 'weights_mean', 'normalized_signal_mean'):
            diag, rows, normal=self.aggregate_fixture()
            if field=='decisions':diag['all_decisions'][field]+=1
            else:diag['all_decisions'][field][0]+=.1
            with self.assertRaises((ValueError, AssertionError)):a.verify_routing_aggregates(diag, rows, normal, .9)


def synthetic_targets(action, inventory):
    """Fixture-only allocation replica; no native environment is imported."""
    remaining=int(inventory);answer=[]
    for fraction in action:
        lots=min(int(np.round(fraction*inventory)), remaining)
        answer.append(lots);remaining-=lots
    answer[-1]+=remaining
    return answer


def trace_fixture():
    entries=[];rows=[]
    experts=np.eye(7,dtype=np.float32)[[1,0,6]]
    for seed, direction, mof, reward in [(11,'buy',.25,1.),(12,'sell',-.25,-1.)]:
        raw=np.array([mof,.1,0.]);z=(raw-NORMAL['mean'])/NORMAL['std']
        weights=a.symbolic_details(z,PARAMETERS)['weights']
        action=(weights.astype(np.float32)[:,None]*experts).sum(0)
        entries.append(dict(seed=seed,time=0.,inventory_before=20.,raw_signals=raw.tolist(),
            normalized_signals=z.tolist(),weights=weights.tolist(),fused_action=action.tolist(),
            rounded_target_lots=synthetic_targets(action,20.),expert_actions=experts.tolist(),
            step_reward=reward,inventory_after=0.))
        rows.append(row(seed,direction,reward,weights=weights))
    return dict(predeclared_seeds=[11,12],decisions=entries),rows,dict(trace_episodes_per_evaluation=2,collapse_threshold=.9)


class TraceTests(unittest.TestCase):
    def test_trace_formula_fusion_target_lots_rewards(self):
        trace, rows, config=trace_fixture()
        decoded, activations=a.verify_trace(trace,rows,PARAMETERS,NORMAL,config,synthetic_targets)
        self.assertEqual(len(decoded),2);self.assertEqual(len(activations),6)
        self.assertEqual(decoded[0]['native_direction'],'buy')
        self.assertEqual(sum(decoded[0]['fused_target_lots']),20)
        self.assertGreater(decoded[0]['L1_action_difference_G'],0)
        self.assertEqual(sum(synthetic_targets(np.array([.3,.2,0.,0.,0.,0.,.5],np.float32),20.)),20)

    def test_trace_tampering_rejected(self):
        cases=['weights','fused_action','rounded_target_lots','normalized_signals','step_reward','inventory_after']
        for field in cases:
            with self.subTest(field=field):
                trace, rows, config=trace_fixture()
                if field in ('step_reward','inventory_after'):trace['decisions'][0][field]+=1
                else:trace['decisions'][0][field][0]+=1
                with self.assertRaises((ValueError, AssertionError)):
                    a.verify_trace(trace,rows,PARAMETERS,NORMAL,config,synthetic_targets)

    def test_trace_missing_duplicate_or_reset_reference_rejected(self):
        for change in ('missing','duplicate','reset'):
            trace, rows, config=trace_fixture()
            if change=='missing':trace['decisions'].pop()
            elif change=='duplicate':trace['decisions'].append(copy.deepcopy(trace['decisions'][0]))
            else:trace['decisions'][0]['raw_signals'][2]=1.
            with self.assertRaises(ValueError):a.verify_trace(trace,rows,PARAMETERS,NORMAL,config,synthetic_targets)


class DiagnosisTests(unittest.TestCase):
    @staticmethod
    def fixture(ci):
        keys=('F_minus_G__BUY','A_minus_G__SELL','Oracle_FA_minus_G__ALL',
            'R1_optimized_minus_G__ALL','Oracle_FA_minus_R1_optimized__ALL')
        analysis=dict(comparisons={key:dict(ci95=list(ci)) for key in keys})
        context=dict(selected_label='selected',utilization={'selected':{
            'BUY':dict(decision_weighted_mean=[.1,.85,.05]),
            'SELL':dict(decision_weighted_mean=[.02,.8,.18])}})
        return context,analysis

    def test_oracle_gap_and_g_heavy_routing_remain_noncausal(self):
        context,analysis=self.fixture([.1,.3])
        analysis['comparisons']['R1_optimized_minus_G__ALL']['ci95']=[-.1,.1]
        result=a.research_diagnosis(context,analysis)
        self.assertIn('Outcome3',result['outcome'])
        self.assertEqual(result['evidence'][0]['label'],'CONTRADICTED')
        self.assertEqual(result['evidence'][1]['label'],'PARTIALLY SUPPORTED')
        self.assertEqual(result['evidence'][3]['label'],'INCONCLUSIVE')
        self.assertIn('not presumed better',result['recommendation']['expected_value'])
        self.assertIsInstance(result['recommendation'],dict)

    def test_no_oracle_router_gap_does_not_establish_underutilization(self):
        context,analysis=self.fixture([-.1,.1])
        result=a.research_diagnosis(context,analysis)
        self.assertEqual(result['evidence'][1]['label'],'INCONCLUSIVE')
        self.assertIn('replication',result['recommendation']['primary'])
        self.assertIn('No practical reward margin',result['practical_relevance'])

    def test_no_mean_oracle_gain_is_an_outcome4_pattern_not_automatic_bo(self):
        context,analysis=self.fixture([-.3,-.1])
        result=a.research_diagnosis(context,analysis)
        self.assertIn('Outcome4',result['outcome'])
        self.assertIn('after review',result['recommendation']['primary'])
        self.assertIn('No training is implemented or authorized',result['recommendation']['expected_value'])


class ArtifactAndCliTests(unittest.TestCase):
    def test_snapshot_tampering_and_deletion_detected(self):
        with tempfile.TemporaryDirectory() as name:
            path=Path(name)/'artifact.json';path.write_text('{"reward":1}',encoding='utf-8')
            before=a.snapshot([path]);a.unchanged(before)
            path.write_text('{"reward":2}',encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'changed'):a.unchanged(before)
            path.unlink()
            with self.assertRaisesRegex(ValueError,'changed'):a.unchanged(before)

    def test_exclusive_json_and_csv_never_overwrite(self):
        with tempfile.TemporaryDirectory() as name:
            directory=Path(name);p=directory/'result.json';c=directory/'episodes.csv'
            a.write_json_new(p,dict(role='offline',values=[1,2]));before=p.read_bytes()
            with self.assertRaises(FileExistsError):a.write_json_new(p,dict(role='other'))
            self.assertEqual(p.read_bytes(),before)
            self.assertEqual(a.read_json(p)['role'],'offline')
            a.write_csv_new(c,[dict(seed=11,values=[1,2]),dict(seed=12,values=[3,4])])
            with c.open(newline='',encoding='utf-8') as stream:
                rows=list(a.csv.DictReader(stream))
            self.assertEqual(rows[0]['seed'],'11');self.assertEqual(json.loads(rows[1]['values']),[3,4])
            with self.assertRaises(FileExistsError):a.write_csv_new(c,[dict(seed=13)])

    def test_output_safety_before_writes(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);runs=root/'regime_market_runs';runs.mkdir()
            existing=runs/'existing';existing.mkdir();marker=existing/'keep';marker.write_text('immutable')
            with mock.patch.object(a,'ROOT',root):
                with self.assertRaisesRegex(ValueError,'overwrite'):a.write_analysis(existing,{}, {}, {})
                with self.assertRaisesRegex(ValueError,'direct child'):a.write_analysis(root/'elsewhere',{}, {}, {})
            self.assertEqual(marker.read_text(),'immutable')

    def test_verify_only_writes_nothing_and_does_not_analyze(self):
        with tempfile.TemporaryDirectory() as name:
            context=dict(checks=[dict(check='fixture',status='PASS')],metadata=dict(selected_bo_trial=64),seeds=[11,12])
            with (
                mock.patch.object(a,'verify_owner',return_value=context),
                mock.patch.object(a,'analyze_verified') as analyze,
                mock.patch.object(a,'write_analysis') as writer,
                contextlib.redirect_stdout(io.StringIO()) as output,
            ):
                a.main(['--verify-only','--phase2-dir',name])
            analyze.assert_not_called();writer.assert_not_called()
            self.assertEqual(json.loads(output.getvalue())['files_written'],0)
            self.assertEqual(list(Path(name).iterdir()),[])

    def test_integrity_failure_precedes_analysis_and_output_creation(self):
        with tempfile.TemporaryDirectory() as name:
            target=Path(name)/'never_created'
            error=a.IntegrityFailure('fixture_hash','tampered',[dict(check='fixture_hash',status='FAIL')])
            with (
                mock.patch.object(a,'verify_owner',side_effect=error),
                mock.patch.object(a,'analyze_verified') as analyze,
                mock.patch.object(a,'write_analysis') as writer,
                contextlib.redirect_stderr(io.StringIO()) as output,
            ):
                with self.assertRaises(SystemExit) as stopped:
                    a.main(['--analyze','--phase2-dir',name,'--output-dir',str(target)])
            self.assertEqual(stopped.exception.code,2);analyze.assert_not_called();writer.assert_not_called()
            self.assertFalse(target.exists());self.assertEqual(json.loads(output.getvalue())['checks'][0]['status'],'FAIL')

    def test_integrity_checker_stops_on_bad_run_config_without_loading_models(self):
        fake=SimpleNamespace(read_sealed=mock.Mock(side_effect=ValueError('bad seal')))
        with mock.patch.dict(sys.modules,{'strategic_router_r1_bo':fake}):
            with self.assertRaises(a.IntegrityFailure) as stopped:a.verify_owner(Path('fixture_only'))
        self.assertEqual(stopped.exception.checks[-1]['status'],'FAIL')
        self.assertEqual(stopped.exception.stage,'sealed_run_configuration')

    def test_cli_rejects_insufficient_resamples(self):
        with self.assertRaises(ValueError):a.parse_args(['--analyze','--bootstrap-replicates','9999'])

    def test_no_optimizer_or_simulation_entrypoint_calls_in_analyzer(self):
        tree=ast.parse(Path(a.__file__).read_text(encoding='utf-8'))
        attributes={node.func.attr for node in ast.walk(tree) if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute)}
        self.assertTrue({'load_selected','read_trials','validate_snapshots'}.issubset(attributes))
        self.assertFalse({'propose','replay_proposals','optimizer_snapshot','make_market','evaluate_policy','exchange','set_parameters','step','reset'} & attributes)
        imports=[node for node in tree.body if isinstance(node,(ast.Import,ast.ImportFrom))]
        top_names={alias.name for node in imports if isinstance(node,ast.Import) for alias in node.names}
        self.assertNotIn('optimize_strategic_router_r1',top_names)
        self.assertNotIn('strategic_router_r1_bo',top_names) # lazy strict-reader import only


if __name__=='__main__':unittest.main()
