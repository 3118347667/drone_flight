"""SB3 PPO on vectorized Isaac Lab environments, standalone flight checkpoints."""
import json
import math
import time

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

from .initialization import initialize
from .wrapper import FlightVecEnv
from verification import save_report


class Progress(BaseCallback):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.i = 0
        self.started = time.monotonic()

    def _on_step(self):
        return True

    def _on_rollout_end(self):
        self.i += 1
        batch = self.model.rollout_buffer
        if not (np.isfinite(batch.observations).all() and np.isfinite(batch.rewards).all()):
            raise FloatingPointError("Non-finite rollout data")
        row = dict(iteration=self.i, steps=self.num_timesteps,
                   elapsed_s=round(time.monotonic()-self.started, 2),
                   mean_step_reward=float(batch.rewards.mean()),
                   mean_goal_distance_m=float(np.linalg.norm(batch.observations[:, :, :3], axis=-1).mean()))
        with (self.args.out / "progress.jsonl").open("a") as f:
            print(json.dumps(row), file=f)
        print("PPO", row, flush=True)


def train(env, args):
    """Run an integral number of PPO rollouts. No visual_fm or RSL-RL imports."""
    torch.set_num_threads(3)
    vec = FlightVecEnv(env)
    steps = args.rollout or (100 if args.task == "bodyrate" else 20)
    count = steps * env.num_envs
    batch_size = min(2048, max(2, count // 4))
    std = args.std or (.045 if args.task == "bodyrate" else .016)
    parameters = dict(n_steps=steps, batch_size=batch_size, learning_rate=args.lr, n_epochs=4,
                      gamma=.99, gae_lambda=.95, clip_range=.2, ent_coef=0.,
                      policy_kwargs=dict(net_arch=dict(pi=[96, 96], vf=[96, 96]), log_std_init=math.log(std)),
                      seed=args.seed, device="cpu", verbose=0)
    if args.checkpoint:
        if args.warmup:
            raise ValueError("Warmup is only valid for fresh actors")
        parameters.pop("policy_kwargs")
        model = PPO.load(args.checkpoint, env=vec, **parameters)
        parameters["policy_kwargs"] = model.policy_kwargs
    else:
        model = PPO("MlpPolicy", vec, **parameters)
    result = {"task": args.task, "ppo": parameters, "envs": env.num_envs, "updates": args.iterations,
              "transitions": count * args.iterations, "warmup": args.warmup}
    if args.warmup:
        result["initialization_final_mse"] = initialize(model, args.task, args.warmup)
        print("INITIALIZED", result, flush=True)
    model.save(args.out / "initial")
    before = torch.cat([p.detach().flatten() for p in model.policy.mlp_extractor.policy_net.parameters()])
    cb = Progress(args)
    model.learn(total_timesteps=count * args.iterations, callback=cb)
    after = torch.cat([p.detach().flatten() for p in model.policy.mlp_extractor.policy_net.parameters()])
    result.update(actor_parameter_delta_l2=float((after-before).norm()), elapsed_s=time.monotonic()-cb.started)
    assert all(torch.isfinite(p).all() for p in model.policy.parameters())
    assert result["actor_parameter_delta_l2"] > 0.
    model.save(args.out / "final")
    save_report(args.out / "training.json", result)
