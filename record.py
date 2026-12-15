"""Export a real Isaac Sim render plus a synchronized physical state CSV."""
import csv
import math
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from verification import save_report, set_target


def add_ring(target):
    """Visual-only 0.5 m ground ring, without any collision geometry."""
    import omni.usd
    from pxr import UsdGeom

    stage = omni.usd.get_context().get_stage()
    ring = UsdGeom.Mesh.Define(stage, "/World/FlightGoalRing")
    points, indices = [], []
    for i in range(96):
        theta = i * math.tau / 96
        for radius in (.47, .5):
            points.append((target[0]+radius*math.cos(theta), target[1]+radius*math.sin(theta), .007))
        a, b = i*2, (i*2+2) % 192
        indices.extend((a, a+1, b+1, b))
    ring.CreatePointsAttr(points)
    ring.CreateFaceVertexCountsAttr([4]*96)
    ring.CreateFaceVertexIndicesAttr(indices)
    ring.CreateSubdivisionSchemeAttr("none")
    ring.CreateDoubleSidedAttr(True)
    ring.CreateDisplayColorAttr([(.08, .87, .48)])


def overlay(task, t, z, distance, speed, rgb, fonts):
    canvas = Image.fromarray(rgb)
    draw = ImageDraw.Draw(canvas, "RGBA")
    title, caption, digits = fonts
    draw.rectangle((0, 0, canvas.width, 78), fill=(8, 19, 33, 226))
    mint = "#60e1bc"
    draw.rectangle((30, 20, 34, 58), fill=mint)
    draw.text((50, 15), "BODY RATE" if task == "bodyrate" else "WAYPOINT", fill="white", font=title)
    draw.text((51, 45), "DJI FPV    /    ISAAC SIM", fill=mint, font=caption)
    for i, (label, value) in enumerate((("TIME", f"{t:.2f} s"), ("ALTITUDE", f"{z:.2f} m"),
                                        ("SPEED", f"{speed:.2f} m/s"), ("TO GOAL", f"{distance:.3f} m"))):
        x = 466 + 202*i
        draw.text((x, 13), label, fill="#a6c0cf", font=caption)
        draw.text((x, 34), value, fill=mint if i == 3 and distance < .5 else "white", font=digits)
    return canvas.tobytes()


@torch.no_grad()
def record(env, agent, args):
    env.reset(seed=args.seed)
    target = torch.tensor([args.target], dtype=torch.float32, device=env.device)
    obs = set_target(env, target)
    add_ring(args.target)
    stride = 2 if args.task == "bodyrate" else 1
    fps = round(1. / (stride * env.step_dt))
    root = Path("/usr/share/fonts/truetype/dejavu")
    fonts = [ImageFont.truetype(str(root / (name+".ttf")), size)
             for name, size in (("DejaVuSans-Bold", 23), ("DejaVuSans", 14), ("DejaVuSansMono", 23))]
    for _ in range(16):
        env.sim.render()
        rgb = env.render()
    if rgb.shape != (720, 1280, 3) or rgb.std() < 1:
        raise RuntimeError(f"Camera warmup failed: {rgb.shape}, std={rgb.std()}")
    duration = 7
    steps = duration * fps * stride
    proc = subprocess.Popen(["/usr/bin/ffmpeg", "-nostdin", "-v", "error", "-f", "rawvideo",
                             "-pixel_format", "rgb24", "-s", "1280x720", "-r", str(fps), "-i", "pipe:0",
                             "-an", "-c:v", "libx264", "-threads", "3", "-pix_fmt", "yuv420p", "-preset",
                             "veryfast", "-crf", "18", "-movflags", "+faststart", str(args.out / "flight.mp4")],
                            stdin=subprocess.PIPE)
    rows = []
    try:
        for i in range(steps):
            action, _ = agent.predict(obs.cpu().numpy(), deterministic=True)
            state, _, dead, timeout, _ = env.step(torch.as_tensor(action, device=env.device))
            obs = state["policy"]
            if (dead | timeout).any() or not torch.isfinite(obs).all():
                raise RuntimeError(f"Invalid flight at step {i+1}")
            t = (i+1) * env.step_dt
            distance, speed = obs[0, :3].norm().item(), obs[0, 10:13].norm().item()
            x, y, z = env.robot.data.root_pos_w[0].tolist()
            rows.append((t, x, y, z, speed, distance))
            if (i+1) % stride == 0:
                proc.stdin.write(overlay(args.task, t, z, distance, speed, env.render(), fonts))
    finally:
        proc.stdin.close()
        code = proc.wait()
    if code:
        raise RuntimeError(f"Video encoder exited with {code}")
    with (args.out / "trajectory.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("time_s", "x_m", "y_m", "z_m", "speed_m_s", "distance_m"))
        writer.writerows(rows)
    save_report(args.out / "video.json", dict(task=args.task, checkpoint=str(args.checkpoint),
                target_m=[*args.target, 1.], duration_s=duration, fps=fps,
                final_distance_m=distance, final_speed_m_s=speed,
                stable_final_second=all(row[-1] < .5 and row[-2] < .3 for row in rows[-round(1/env.step_dt):])))

