
from supersuit.vector.sb3_vector_wrapper import SB3VecEnvWrapper


class SeededSB3VecEnvWrapper(SB3VecEnvWrapper):
    """
    Compatibility adapter between SuperSuit and SB3.

    SB3 calls vec_env.seed(seed) before reset().
    Gymnasium-style vector environments receive
    the seed through reset(seed=seed).

    Three agent slots share ONE SUMO instance,
    so they also share one simulation seed.
    """

    def __init__(self, venv):
        super().__init__(venv)
        self._pending_seed = None

    def seed(self, seed=None):
        self._pending_seed = (
            None if seed is None else int(seed)
        )

        # Return a seed entry for each agent slot.
        # These are NOT independent SUMO seeds.
        return [self._pending_seed] * self.num_envs

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.seed(seed)

        observations, infos = self.venv.reset(
            seed=self._pending_seed,
            options=options,
        )

        self.reset_infos = infos
        self._pending_seed = None

        return observations
