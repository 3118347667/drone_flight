"""Launch Isaac Sim before importing environment modules. Use bash run.sh --help."""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import traceback

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Train or evaluate a single DJI FPV per Isaac Lab scene.")
parser.add_argument("task", choices=("bodyrate", "waypoint"))
parser.add_argument("mode", choices=("physics", "train", "evaluate", "video"))
parser.add_argument("--out", required=True, type=Path, help="New directory for results")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--num-envs", type=int, default=4)
parser.add_argument("--iterations", type=int, default=1)
parser.add_argument("--rollout", type=int, help="Policy steps per scene per update (100 bodyrate, 20 waypoint)")
parser.add_argument("--checkpoint", type=Path, help="SB3 .zip file to evaluate, record or resume")
parser.add_argument("--warmup", type=int, default=0, help="Optional supervised initialization steps")
parser.add_argument("--lr", type=float, default=3e-5)
parser.add_argument("--std", type=float)
parser.add_argument("--goal-range", type=float, default=10., help="Half-width of the training/evaluation square, in m")
parser.add_argument("--target", type=float, nargs=2, default=[3.0, 1.5], help="Video goal x y in m at z=1 m")
# AppLauncher probes the parser with help disabled, including required positional arguments.
if "-h" in sys.argv or "--help" in sys.argv:
    parser.print_help()
    sys.exit(0)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.mode == "video":
    args.enable_cameras = True
    args.num_envs = 1
if args.mode in ("evaluate", "video") and not (args.checkpoint and args.checkpoint.is_file()):
    parser.error("A saved SB3 .zip checkpoint is required")
if args.checkpoint and (args.checkpoint.suffix != ".zip" or not args.checkpoint.is_file()):
    parser.error("Select an existing flight checkpoint (.zip)")
if args.num_envs <= 0 or args.iterations <= 0 or args.warmup < 0 or (args.rollout is not None and args.rollout <= 0):
    parser.error("Environment count, iterations and rollout must be positive and warmup nonnegative")
if args.mode == "train" and args.rollout == 1 and args.num_envs == 1:
    parser.error("PPO requires at least two samples per update")
if args.mode == "train" and args.checkpoint and (args.warmup or args.std is not None):
    parser.error("A saved policy already has actor parameters and exploration noise. Omit --warmup and --std.")
if any(not math.isfinite(x) or x <= 0 for x in [args.lr, args.goal_range, *([] if args.std is None else [args.std])]):
    parser.error("Learning rate, goal range and standard deviation must be positive finite numbers")
if args.mode == "physics" and args.num_envs < 4:
    parser.error("Physics validation requires at least four environments")
args.out.mkdir(parents=True, exist_ok=False)
(args.out / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))
app = AppLauncher(args).app


def main():
    import gymnasium as gym
    import torch

    from envs import quadcopter_bodyrate_env, quadcopter_waypoint_env
    from verification import check_physics, evaluate

    body = args.task == "bodyrate"
    cfg = (quadcopter_bodyrate_env.QuadcopterBodyrateEnvCfg() if body
           else quadcopter_waypoint_env.QuadcopterWaypointEnvCfg())
    cfg.scene.num_envs = args.num_envs
    cfg.sim.device = args.device
    cfg.seed = args.seed
    cfg.enable_ros = os.environ.get("FLIGHT_ROS") == "1"
    cfg.goal_range = args.goal_range
    cfg.goal_reset_period = 10.0 if args.mode == "train" else 60.0
    cfg.debug_vis = args.mode == "video"
    if not body:
        cfg.debug_vis_action = cfg.debug_vis_traj = False
    if cfg.enable_ros:
        import rclpy
        rclpy.init()
    if cfg.debug_vis:
        x, y = args.target
        radius = math.hypot(x, y)
        dx, dy = (x/radius, y/radius) if radius else (1., 0.)
        distance = max(2.6, 1.15*radius)
        cfg.sim.render_interval = cfg.decimation
        cfg.viewer.resolution = (1280, 720)
        cfg.viewer.eye = (x/2 + distance*dy, y/2 - distance*dx, .7 + .51*distance)
        cfg.viewer.lookat = (x/2, y/2, .72)
    name = "FAST-Quadcopter-" + ("Bodyrate" if body else "Waypoint")
    env = None
    try:
        env = gym.make(name, cfg=cfg, render_mode="rgb_array" if cfg.debug_vis else None)
        raw = env.unwrapped
        print("SIM", name, raw.num_envs, raw.step_dt, raw.robot.data.body_names,
              raw.robot.data.joint_names, raw.robot_mass, raw.robot_inertia, flush=True)
        if args.mode == "physics":
            check_physics(raw, args)
        elif args.mode == "train":
            from reinforcement_learning.sb3.train import train
            train(raw, args)
        else:
            from stable_baselines3 import PPO
            agent = PPO.load(args.checkpoint, device="cpu")
            if agent.action_space.shape != (cfg.action_space,) or agent.observation_space.shape != (16,):
                raise ValueError(f"Checkpoint is incompatible with {args.task}")
            if args.mode == "video":
                from record import record
                record(raw, agent, args)
            else:
                evaluate(raw, agent, args)
    finally:
        if env is not None:
            env.close()
        if cfg.enable_ros:
            rclpy.shutdown()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        (args.out / "error.log").write_text(traceback.format_exc())
        traceback.print_exc()
        raise
    finally:
        app.close()
