"""Optional synthetic PD demonstrations for a fresh SB3 actor. No simulator state or checkpoint."""
import torch


def examples(task, n, device):
    """16 columns in environment order. Distances in m, speeds in m/s, rates in rad/s."""
    def normal(width):
        return torch.randn(n, width, device=device)

    error = normal(3)
    error[:, :2] *= torch.rand(n, 1, device=device).square() * 7 + .4
    error[:, 2] *= .25
    velocity = normal(3)
    velocity[:, 2] *= .45
    direction = error[:, :2] / torch.sqrt(error[:, :2].square().sum(1, keepdim=True) + 1.5**2)
    # Mix coasting, departure and recovery states.
    velocity[:n//2, :2] = direction[:n//2] * torch.rand(n//2, 1, device=device) * 2 + .2*normal(2)[:n//2]
    velocity[:n//2, 2] *= .3
    error[:n//2, 2] *= .35
    roll, pitch, yaw = (.12 * normal(3)).unbind(1)
    cr, cp, cy = (torch.stack((roll, pitch, yaw))*.5).cos()
    sr, sp, sy = (torch.stack((roll, pitch, yaw))*.5).sin()
    q = torch.stack((cr*cp*cy + sr*sp*sy, sr*cp*cy - cr*sp*sy,
                     cr*sp*cy + sr*cp*sy, cr*cp*sy - sr*sp*cy), 1)
    gravity = torch.stack((pitch.sin(), -roll.sin()*pitch.cos(), -roll.cos()*pitch.cos()), 1)
    obs = torch.cat((error, q, gravity, velocity, .3*normal(3)), 1)
    acceleration = 2.1 * (2.1*direction - velocity[:, :2])
    az = 5*error[:, 2] - 3.6*velocity[:, 2]
    if task == "bodyrate":
        ax, ay = acceleration.unbind(1)
        # Small-angle attitude feedback, world horizontal acceleration to body rates.
        target_roll = (yaw.sin()*ax - yaw.cos()*ay)/9.81
        target_pitch = (yaw.cos()*ax + yaw.sin()*ay)/9.81
        thrust = (1 + az/9.81) / (-gravity[:, 2]).clamp_min(.7) - 1
        labels = torch.stack((thrust, 5*(target_roll-roll), 5*(target_pitch-pitch), -1.5*yaw), 1)
    else:
        acc = torch.cat((acceleration, az[:, None]), 1)
        # Constant acceleration reference over the 0.5 s planning horizon.
        labels = torch.cat((.5*velocity + .125*acc, (velocity + .5*acc)/3, acc/10), 1)
    return obs, labels.clamp(-1., 1.)


def initialize(agent, task, steps):
    actor = agent.policy
    opt = torch.optim.Adam([*actor.mlp_extractor.policy_net.parameters(), *actor.action_net.parameters()], lr=.003)
    for i in range(steps):
        if i == int(steps*.8):
            opt.param_groups[0]["lr"] = .0005
        obs, target = examples(task, 1024, agent.device)
        pred = actor.get_distribution(obs).distribution.mean
        loss = (pred - target).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return float(loss.detach())
