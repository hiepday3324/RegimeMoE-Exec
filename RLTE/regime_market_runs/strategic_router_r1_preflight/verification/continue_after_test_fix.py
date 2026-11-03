"""Complete the original immutable audit config after a test-serialization fix.

First attempt stopped before collecting any research episodes. Its failed test
report remains intact. No production source or experimental setting changes.
"""
import importlib.util
import json
import sys
import time
from pathlib import Path

V=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('r1_audit',V/'run_signal_audit.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)


def main():
    start=time.monotonic()
    old=json.loads((a.OUT/'experiment_config.json').read_text())
    a.require(old['diagnostic_source_sha256']==a.s.old.hash_file(V/'run_signal_audit.py'),'Original audit runner changed.')
    a.require(not (a.OUT/'decision_metrics.csv').exists(),'Refuse to repeat/overwrite collected episodes.')
    report=a.s.audit_tools.audit_seed_history([a.ROOT],a.BLOCKS,exclude=[a.OUT])
    a.s.audit_tools.require_clean_audit(report)
    a.write(V/'tests_v2/seed_preflight.json',report)
    inputs=a.load_models();before=a.identity(inputs)
    a.require(inputs.provenance==old['checkpoints'],'Checkpoint/config differs from first attempt.')
    spec=importlib.util.spec_from_file_location('r1_tests_v2',V/'test_signal_audit_v2.py')
    tests=importlib.util.module_from_spec(spec);spec.loader.exec_module(tests)
    result=tests.run(a,inputs)
    a.require(result['passed'],'Tests failed; collection forbidden.')
    a.write(V/'tests_v2/continuation.json',dict(original_config_sha256=a.s.old.hash_file(a.OUT/'experiment_config.json'),
        reason='Fix serialization of order objects in diagnostic nonmutation test only.',
        prior_failed_test_report='verification/native_test_results.json',prior_research_episodes=0,
        test_source_sha256=a.s.old.hash_file(V/'test_signal_audit_v2.py')))
    episodes=[];decisions=[];events=[];native=[];collection_start=time.monotonic()
    for policy in a.POLICIES:
        for k in range(32):
            seed=a.BLOCKS['diagnostic']['start']+k
            r=a.rollout(inputs,policy,seed,True)
            episodes.append(r['episode']);decisions.extend(r['rows'])
            events.extend(dict(policy=policy,seed=seed,**e) for e in r['events'])
            native.append(dict(policy=policy,seed=seed,signature=r['signature']))
            a.require(before==a.identity(inputs),'Expert state changed.')
            if (k+1)%8==0:print(f'[diagnostic] {policy}: {k+1}/32',flush=True)
    a.require(len(episodes)==160,'Episode count differs from predeclared budget.')
    a.csv_new(a.OUT/'episode_metrics.csv',episodes)
    a.csv_new(a.OUT/'decision_metrics.csv',decisions)
    a.csv_new(a.OUT/'market_event_evidence.csv',events)
    a.write(a.OUT/'trajectory_signatures.json',native)
    a.write(a.OUT/'collection_complete.json',dict(passed=True,episodes=len(episodes),decisions=len(decisions),
        collection_seconds=time.monotonic()-collection_start,total_seconds=time.monotonic()-start,
        checkpoint_states_before=before,checkpoint_states_after=a.identity(inputs),
        no_training=True,no_BO=True,no_R1_implementation=True))


if __name__=='__main__':main()
