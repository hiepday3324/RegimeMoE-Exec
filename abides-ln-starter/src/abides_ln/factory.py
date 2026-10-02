from __future__ import annotations

from .config import ExecutionConfig


def make_env(backend="toy", config: ExecutionConfig | None = None, repo_root=None):
    if backend == "toy":
        from .toy_env import ToyExecutionEnv

        return ToyExecutionEnv(config)
    if backend in ("abides-fixture", "abides-rmsc04"):
        from .live_abides import AbidesLogisticNormalEnv

        return AbidesLogisticNormalEnv(
            config, repo_root, market=backend[len("abides-") :]
        )
    raise ValueError(f"unknown backend: {backend}")


def add_environment_arguments(parser):
    parser.add_argument(
        "--backend", choices=("toy", "abides-fixture", "abides-rmsc04"), default="toy"
    )
    parser.add_argument(
        "--repo-root", help="RegimeMoE-Exec directory, or its ABIDES directory"
    )
    parser.add_argument(
        "--config", help="JSON ExecutionConfig; defaults to the smoke configuration"
    )
    parser.add_argument("--seed", type=int, default=7)
