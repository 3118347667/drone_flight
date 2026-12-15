"""Common state layout for both flight tasks. No clock or goal mutation."""
import torch


def policy_state(env, ids=slice(None)):
    """Return [N,16]: world error (m), WXYZ, body gravity direction, world v and omega (SI)."""
    data = env.robot.data
    return torch.cat((
        env.goal[ids] - data.root_pos_w[ids],
        data.root_quat_w[ids],
        data.projected_gravity_b[ids],
        data.root_vel_w[ids],
    ), dim=1)

