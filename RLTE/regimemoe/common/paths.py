"""Resolve current sources and the original paths stored in frozen receipts."""
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "regime_market_runs"

# The old root filenames are stable identifiers in some recorded configurations.
MOVED_SOURCES = {
    "analyze_strategic_router_phase4a.py": "experiments/classification/analyze_strategic_router_phase4a.py",
    "analyze_strategic_router_phase4b.py": "diagnostics/analyze_strategic_router_phase4b.py",
    "check_strategic_router_r1.py": "experiments/optimization/check_strategic_router_r1.py",
    "dynamic_strategic.py": "regimemoe/environments/dynamic/dynamic_strategic.py",
    "evaluate_dynamic_strategic.py": "experiments/dynamic/evaluate_dynamic_strategic.py",
    "evaluate_generalist_ablation_v6.py": "experiments/ablations/evaluate_generalist_ablation_v6.py",
    "evaluate_hybrid_temporal60.py": "experiments/stationary/evaluate_hybrid_temporal60.py",
    "evaluate_regime_moe_specialists.py": "experiments/stationary/evaluate_regime_moe_specialists.py",
    "evaluate_regime_moe_specialists_v2.py": "experiments/stationary/evaluate_regime_moe_specialists_v2.py",
    "evaluate_strategic_router_phase4b.py": "experiments/stationary/evaluate_strategic_router_phase4b.py",
    "evaluate_strategic60_causal_selector.py": "experiments/stationary/evaluate_strategic60_causal_selector.py",
    "evaluate_strategic60_gfa_10k.py": "experiments/stationary/evaluate_strategic60_gfa_10k.py",
    "evaluate_strategic60_hybrid_vs_static_10k.py": "experiments/stationary/evaluate_strategic60_hybrid_vs_static_10k.py",
    "evaluate_strategic60_selector_ablation.py": "experiments/ablations/evaluate_strategic60_selector_ablation.py",
    "optimize_strategic_router_r1.py": "experiments/optimization/optimize_strategic_router_r1.py",
    "optimize_strategic_router_r2.py": "experiments/optimization/optimize_strategic_router_r2.py",
    "run_temporal_router20.py": "experiments/classification/run_temporal_router20.py",
    "run_temporal_router60.py": "experiments/classification/run_temporal_router60.py",
    "strategic_router_phase4b.py": "regimemoe/routing/static/strategic_router_phase4b.py",
    "strategic_router_r1_bo.py": "regimemoe/routing/r1/strategic_router_r1_bo.py",
    "strategic_router_r1_common.py": "regimemoe/routing/r1/strategic_router_r1_common.py",
    "strategic_router_r1_signals.py": "regimemoe/routing/r1/strategic_router_r1_signals.py",
    "strategic_router_r2.py": "regimemoe/routing/r2/strategic_router_r2.py",
    "strategic_training_common.py": "regimemoe/training/strategic20/strategic_training_common.py",
    "strategic60_selector_common.py": "regimemoe/routing/static/strategic60_selector_common.py",
    "strategic60_training_common.py": "regimemoe/training/strategic60/strategic60_training_common.py",
    "temporal_router20.py": "regimemoe/routing/temporal/temporal_router20.py",
    "temporal_router60.py": "regimemoe/routing/temporal/temporal_router60.py",
    "train_regime_moe_market_v6.py": "regimemoe/training/legacy/train_regime_moe_market_v6.py",
    "train_regime_moe_specialists.py": "regimemoe/training/legacy/train_regime_moe_specialists.py",
    "train_strategic_generalist.py": "experiments/training/train_strategic_generalist.py",
    "train_strategic_specialists.py": "experiments/training/train_strategic_specialists.py",
    "train_strategic60_causal_selector.py": "experiments/classification/train_strategic60_causal_selector.py",
    "train_strategic60_generalist.py": "experiments/training/train_strategic60_generalist.py",
    "train_strategic60_specialists.py": "experiments/training/train_strategic60_specialists.py",
}
_HISTORICAL_ONLY = frozenset({
    "diagnose_pressure_regimes.py",
    "evaluate_generalist_ablation_a2.py",
    "evaluate_regime_moe_router.py",
    "optimize_regime_moe_router.py",
    "train_regime_moe_market_a2.py",
})
_HISTORICAL_HANDOFFS = frozenset({
    "PHASE3_R2_IMPLEMENTATION_HANDOFF.md",
    "PHASE4A_CAUSAL_ORACLE_FEASIBILITY_HANDOFF.md",
    "PHASE4B_FROZEN_SELECTOR_IMPLEMENTATION_HANDOFF.md",
})
_ARCHIVED_ROOTS = ("/mnt/d/RegimeMoE-Exec/RLTE", "D:/RegimeMoE-Exec/RLTE")


def recorded_location(value, *, root=ROOT):
    """Resolve a persisted location, including independently supplied run roots."""
    text = str(value).replace("\\", "/")
    for prefix in _ARCHIVED_ROOTS:
        if text == prefix or text.startswith(prefix + "/"):
            text = text[len(prefix):].lstrip('/') or '.'
            break
    if not text:
        raise ValueError('Missing recorded path')
    relative = Path(text)
    if ".." in relative.parts or (":" in text and not relative.is_absolute()):
        raise ValueError(f"Invalid recorded path: {value}")
    return (Path(root).resolve() / relative).resolve()


def project_path(value, *, root=ROOT):
    """Resolve a project input and reject paths outside that project."""
    root = Path(root).resolve()
    path = recorded_location(value, root=root)
    if not path.is_relative_to(root) or path == root:
        raise ValueError(f"Recorded path is outside the project: {value}")
    return path


def source_path(value, *, root=ROOT):
    """Locate active source without changing paths to run artifacts."""
    path = project_path(value, root=root)
    relative = path.relative_to(Path(root).resolve()).as_posix()
    destination = MOVED_SOURCES.get(relative)
    return project_path(destination, root=root) if destination else path


def historical_python_source(value):
    """Recognize producer source paths, excluding native files and run owners."""
    path = project_path(value).relative_to(ROOT)
    return path.suffix == '.py' and (
        path.as_posix() in MOVED_SOURCES
        or path.as_posix() in _HISTORICAL_ONLY
        or path.parts[0] in {'regimemoe', 'experiments', 'diagnostics', 'tests'}
    )


def historical_dependency(value):
    """Identify retired producer code and known missing historical handoffs."""
    path = project_path(value)
    return historical_python_source(path) or (
        path.parent == ROOT and path.name in _HISTORICAL_HANDOFFS and not path.exists()
    )


def verify_recorded_files(hashes, hash_file):
    """Verify sealed dependencies while retaining old code hashes as metadata."""
    for name, digest in hashes.items():
        path = project_path(name)
        if not historical_dependency(path) and hash_file(path) != digest:
            raise ValueError(f"Recorded artifact or native dependency changed: {name}")


def new_run_owner(value, *, prefix):
    """Validate a new flat owner name without creating it."""
    owner = Path(value)
    target = owner.resolve()
    if owner.is_symlink() or target.parent != RUNS or not target.name.startswith(prefix):
        raise ValueError(f"Use a {prefix} owner directly under regime_market_runs: {value}")
    return target
