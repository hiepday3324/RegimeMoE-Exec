# RegimeMoE-Exec

Regime-aware execution experiments built on the native RLTE simulator. The router identifies market regimes. The G/F/A experts learn execution behavior.

- [RLTE layout](RLTE/docs/REPOSITORY_STRUCTURE.md)
- [Migration map and verification](RLTE/docs/MIGRATION_MAP.md)
- [Run guide](RLTE/docs/RUN_GUIDE.md)
- [Original RLTE instructions](RLTE/read-me.md)
- [ABIDES](ABIDES/README.md) and [JAX-LOB](JAX-LOB/README.md) remain independent implementations. See the [repository license](LICENSE).

Run migrated entry points with `python -m` from `RLTE/`. Published research inputs and outputs remain under their original owners in `RLTE/regime_market_runs/`. A checkout does not include the local frozen artifacts.
