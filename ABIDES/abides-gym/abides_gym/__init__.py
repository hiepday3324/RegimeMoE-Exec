from gym.envs.registration import register

from .envs import *


# REGISTER ENVS FOR GYM USE

register(
    id="markets-daily_investor-v0",
    entry_point=SubGymMarketsDailyInvestorEnv_v0,
)

register(
    id="markets-execution-v0",
    entry_point=SubGymMarketsExecutionEnv_v0,
)


# Ray is optional for simulation-only rollouts. Keep registration when installed.
try:
    from ray.tune.registry import register_env
except ModuleNotFoundError as error:
    if error.name != "ray":
        raise
else:
    register_env(
        "markets-daily_investor-v0",
        lambda config: SubGymMarketsDailyInvestorEnv_v0(**config),
    )
    register_env(
        "markets-execution-v0",
        lambda config: SubGymMarketsExecutionEnv_v0(**config),
    )
