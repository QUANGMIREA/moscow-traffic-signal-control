
from stable_baselines3.common.env_checker import check_env
from single_tls_env import SingleTLSEnv

env = SingleTLSEnv(
    episode_seconds=3600,
    decision_interval=5,
    demand_scale=4.0,
)

try:
    print("Checking Gymnasium environment...")
    check_env(env, warn=True)
    print("PASS: SB3 ENV CHECK")
finally:
    env.close()
