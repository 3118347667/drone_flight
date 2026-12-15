"""Flight checks and independent state-based evaluation, with automatic resets censored."""
import json
import numpy as np
import torch


def save_report(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False))
    print("RESULT", json.dumps(data, allow_nan=False), flush=True)


def set_target(env, xy):
    env.goal[:, :2] = env.scene.env_origins[:, :2] + xy
    env.goal[:, 2] = 1.
    env.prev_dist_to_goal = (env.goal - env.robot.data.root_pos_w).norm(dim=1)
    env.reset_goal_timer.zero_()
    return env._get_observations()["policy"]


@torch.no_grad()
def check_physics(env, args):
    obs, _ = env.reset(seed=args.seed)
    n, dt = env.num_envs, env.step_dt
    assert obs["policy"].shape == (n, 16)
    assert len(env.body_id) == 1 and set(env.robot.data.joint_names) == {f"m{i}_joint" for i in range(1, 5)}
    start = env.robot.data.root_pos_w.clone()
    actions = torch.zeros(n, env.cfg.action_space, device=env.device)
    report = {"task": args.task, "seed": args.seed, "num_envs": n,
              "mass_kg": env.robot_mass.item(), "inertia": env.robot_inertia.tolist(),
              "dt_s": dt, "physics_dt_s": env.physics_dt}
    if args.task == "bodyrate":
        actions[1, 0] = -1.
        actions[2, 1] = .35
        actions[3, 2] = -.35
        for _ in range(5):
            env.step(actions)
        report["free_fall_drop_m"] = (start[1, 2] - env.robot.data.root_pos_w[1, 2]).item()
        report["roll_pitch_response_rad_s"] = [env.robot.data.root_ang_vel_b[2, 0].item(),
                                                env.robot.data.root_ang_vel_b[3, 1].item()]
        assert .035 < report["free_fall_drop_m"] < .065, report
        assert report["roll_pitch_response_rad_s"][0] > .15 and report["roll_pitch_response_rad_s"][1] < -.15, report
    else:
        actions[1, 0] = .1
        actions[2, 0] = -.1
        for _ in range(6):
            env.step(actions)
        report["x_response_m"] = (env.robot.data.root_pos_w[1:3, 0] - start[1:3, 0]).tolist()
        assert report["x_response_m"][0] > .02 and report["x_response_m"][1] < -.02, report
    report["undriven_neighbor_drift_m"] = (env.robot.data.root_pos_w[0] - start[0]).norm().item()
    assert report["undriven_neighbor_drift_m"] < .01
    env.reset()
    actions.zero_()
    peak = torch.zeros(n, device=env.device)
    for _ in range(round(2 / dt)):
        obs, r, dead, timeout, _ = env.step(actions)
        assert torch.isfinite(obs["policy"]).all() and torch.isfinite(r).all()
        assert not (dead | timeout).any()
        peak = torch.maximum(peak, (env.robot.data.root_pos_w - start).norm(dim=1))
    report["hover_peak_error_2s_m"] = peak.max().item()
    assert peak.max() < .03, report
    # Force a single physical failure, then check automatic per-environment reset.
    pose = env.robot.data.root_link_state_w[0:1, :7].clone()
    pose[:, 2] = .35
    env.robot.write_root_pose_to_sim(pose, torch.tensor([0], device=env.device))
    _, _, dead, _, _ = env.step(actions)
    assert dead[0] and not dead[1:].any() and env.episode_length_buf[0] == 0
    if args.task == "waypoint":
        assert not env.has_prev_traj[0] and env.has_prev_traj[1:].all()
    assert abs(env.robot.data.root_pos_w[0, 2].item() - 1.) < .02
    report["isolated_reset"] = True
    # Force a timeout in just one scene and check PPO's bootstrapping input.
    from reinforcement_learning.sb3.wrapper import FlightVecEnv
    vec = FlightVecEnv(env)
    vec.reset()
    env.episode_length_buf[1] = env.max_episode_length - 2
    env.goal[1] = env.robot.data.root_pos_w[1] + env.goal.new_tensor([2., -1., 0.])
    current, _, done, info = vec.step(actions.cpu().numpy())
    assert np.flatnonzero(done).tolist() == [1] and info[1]["TimeLimit.truncated"]
    terminal = info[1]["terminal_observation"]
    assert np.allclose(terminal[:3], [2., -1., 0.], atol=1e-4), terminal
    assert not np.allclose(terminal, current[1])
    report["timeout_observation_before_reset"] = True
    save_report(args.out / "physics.json", report)


@torch.no_grad()
def evaluate(env, agent, args):
    """One 10 s goal per scene. Failures stay failed even after Isaac Lab resets."""
    n = env.num_envs
    env.reset(seed=args.seed)
    xy = np.random.default_rng(args.seed).uniform(-args.goal_range, args.goal_range, (n, 2))
    obs = set_target(env, torch.as_tensor(xy, device=env.device, dtype=torch.float32))
    frames = []
    for _ in range(round(10 / env.step_dt)):
        action, _ = agent.predict(obs.cpu().numpy(), deterministic=True)
        obs, reward, dead, timeout, _ = env.step(torch.as_tensor(action, device=env.device))
        obs = obs["policy"]
        if not (torch.isfinite(obs).all() and torch.isfinite(reward).all()):
            raise FloatingPointError("Invalid rollout")
        frames.append(torch.cat((obs[:, :3], obs[:, 10:13], (dead | timeout)[:, None]), 1))
    trace = torch.stack(frames).cpu().numpy()
    valid = ~np.maximum.accumulate(trace[:, :, 6].astype(bool), axis=0)
    dist = np.linalg.norm(trace[:, :, :3], axis=2)
    speed = np.linalg.norm(trace[:, :, 3:6], axis=2)
    hit = (dist < .5) & valid
    stable = (hit & (speed < .3))[-round(1 / env.step_dt):].all(axis=0)
    surviving = valid[-1]
    first = np.where(hit.any(0), (hit.argmax(0) + 1) * env.step_dt, np.nan)
    np.savez_compressed(args.out / "cases.npz", xy=xy, trace=trace, valid=valid, stable=stable, first=first)
    save_report(args.out / "evaluation.json", {
        "task": args.task, "checkpoint": str(args.checkpoint), "seed": args.seed, "n": n,
        "goal_range_m": args.goal_range, "horizon_s": 10, "reached": int(hit.any(0).sum()),
        "stable_final_second": int(stable.sum()), "crashed_or_reset": int((~surviving).sum()),
        "mean_final_distance_survivors_m": float(dist[-1, surviving].mean()) if surviving.any() else None,
        "mean_arrival_s_reached": float(np.nanmean(first)) if hit.any() else None,
        "peak_altitude_error_survivors_m": float(np.abs(trace[:, surviving, 2]).max()) if surviving.any() else None,
    })
