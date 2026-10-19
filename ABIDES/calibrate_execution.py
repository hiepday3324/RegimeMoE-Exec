"""Recalibrate router to RegimeMoE(1) equations; preserve expert weights exactly."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
root = Path(__file__).resolve().parent
for package in ('abides-core', 'abides-markets', 'abides-gym'):
    sys.path.insert(0, str(root / package))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', default=str(root / 'checkpoints' / 'rmsc04-smoke'))
    parser.add_argument('--output', default=str(root / 'checkpoints' / 'rmsc04-draft-formulas'))
    parser.add_argument('--bo-calls', type=int, default=4)
    parser.add_argument('--device', default='cpu', help='expert inference device: cpu, cuda, cuda:N, or auto; skopt stays on CPU')
    args = parser.parse_args()
    source, output = Path(args.checkpoint), Path(args.output)
    if output.exists():
        parser.error('choose a new output directory')
    from abides_gym.execution.learning import load_experts, calibrate_router, evaluate
    from abides_gym.execution.moe import SymbolicRouter
    experts, manifest = load_experts(source, device=args.device)
    profile = manifest.get('market_profile', 'rmsc04')
    train, val, test = (manifest[k] for k in ('training_seeds', 'validation_seeds', 'test_seeds'))
    if set(train) & set(test) or set(val) & set(test):
        parser.error('train/validation/test seeds overlap')
    router, trials = calibrate_router(experts, train, val, args.bo_calls, manifest['seed'], profile=profile)
    results = (evaluate(experts, test, router, profile=profile)
               + evaluate(experts, test, router, mode='single', profile=profile))
    old_formula = manifest.get('router_formula', 'Report2:product-evidence')
    old_router = manifest['router']
    manifest.update(format_version=2, router_formula=SymbolicRouter.FORMULA,
                    router=router.as_dict(), router_trials=trials, test_results=results,
                    recalibration={'previous_formula': old_formula, 'previous_router': old_router,
                                   'compute': experts[0].compute, 'market_profile': profile,
                                   'expert_weights_unchanged': True,
                                   'normalization_trajectories': 'frozen generalist on training seeds only',
                                   'test_note': 'reused smoke seeds, not a fresh research benchmark'})
    output.mkdir(parents=True)
    hashes = {}
    for name in ('F.pt', 'G.pt', 'A.pt'):
        shutil.copyfile(source / name, output / name)
        a = hashlib.sha256((source / name).read_bytes()).hexdigest()
        b = hashlib.sha256((output / name).read_bytes()).hexdigest()
        assert a == b
        hashes[name] = b
    manifest['recalibration']['expert_sha256'] = hashes
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(json.dumps(dict(event='recalibrated', test_results=results, expert_sha256=hashes)), flush=True)


if __name__ == '__main__':
    main()
