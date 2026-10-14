# RegimeMoE-Exec



## ABIDES-Gym Logistic-Normal integration

See [the implementation and run instructions](abides-ln-starter/ORIGINAL_GYM.md)
for the original execution environment with allocation actions and no training.

## Native ABIDES-Gym MoE inference

Run `python ABIDES/run_execution.py --policy moe` or select `--policy logistic-normal`. Both use the same original Gym execution environment and allocation adapter. See [quickstart](ABIDES/MOE_QUICKSTART.md). Without a checkpoint the demo experts are untrained. Staged training and saved rmsc04 smoke checkpoints are now included; see the quickstart for setup, limitations and measured results.

Router formula correction: [RegimeMoE(1) equation mapping](ABIDES/DRAFT_FORMULAS.md). Use the format-v2 `ABIDES/checkpoints/rmsc04-draft-formulas` bundle; legacy product-router bundles must be recalibrated.
