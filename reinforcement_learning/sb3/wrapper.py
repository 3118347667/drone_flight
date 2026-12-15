"""Expose pre-reset observations to SB3 when Isaac Lab has already reset a scene."""
import numpy as np
from gymnasium import spaces
from isaaclab_rl.sb3 import Sb3VecEnvWrapper


class FlightVecEnv(Sb3VecEnvWrapper):
    def __init__(self, env):
        super().__init__(env)
        self.action_space = spaces.Box(-1., 1., (env.cfg.action_space,), np.float32)

    def step_wait(self):
        obs, rewards, dones, infos = super().step_wait()
        ids = np.flatnonzero(dones)
        if len(ids):
            # DirectRLEnv passes the nonzero reset ids to _reset_idx in ascending order.
            final = self.unwrapped.final_policy_state.cpu().numpy()
            if len(final) != len(ids):
                raise RuntimeError("Unexpected number of pre-reset observations")
            for scene_id, state in zip(ids, final):
                infos[scene_id]["terminal_observation"] = state
        return obs, rewards, dones, infos

