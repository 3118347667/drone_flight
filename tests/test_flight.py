import unittest
from types import SimpleNamespace

import torch

from envs.observations import policy_state
from reinforcement_learning.sb3.initialization import examples
from utils.minco import MinJerkOpt
from utils.utils import quat_to_ang_between_z_body_and_z_world


class TestFlight(unittest.TestCase):
    def test_policy_state_layout_and_snapshot(self):
        data = SimpleNamespace(root_pos_w=torch.tensor([[1., 2., 3.], [0., 0., 1.]]),
                               root_quat_w=torch.tensor([[1., 0., 0., 0.]]).repeat(2, 1),
                               projected_gravity_b=torch.tensor([[0., 0., -1.]]).repeat(2, 1),
                               root_vel_w=torch.arange(12.).view(2, 6))
        env = SimpleNamespace(goal=torch.tensor([[2., 2., 1.], [2., -1., 1.]]),
                              robot=SimpleNamespace(data=data))
        snapshot = policy_state(env, torch.tensor([1]))
        torch.testing.assert_close(snapshot, policy_state(env)[1:])
        env.goal.zero_()
        data.root_vel_w.zero_()
        torch.testing.assert_close(snapshot, torch.tensor([[2., -1., 0., 1., 0., 0., 0., 0., 0., -1.,
                                                           6., 7., 8., 9., 10., 11.]]))

    def test_demonstration_units_and_bounds(self):
        torch.manual_seed(9)
        for task, size in (("bodyrate", 4), ("waypoint", 9)):
            obs, targets = examples(task, 129, "cpu")
            self.assertEqual(obs.shape, (129, 16))
            self.assertEqual(targets.shape, (129, size))
            self.assertTrue(torch.isfinite(obs).all() and (targets.abs() <= 1.).all())
            torch.testing.assert_close(obs[:, 3:7].norm(dim=1), torch.ones(129))
            torch.testing.assert_close(obs[:, 7:10].norm(dim=1), torch.ones(129))

    def test_segment_constraints_and_jerk(self):
        generator = torch.Generator().manual_seed(42)
        head = torch.randn(9, 3, 3, generator=generator)
        tail = torch.randn(9, 3, 3, generator=generator)
        duration = torch.linspace(.4, 1.3, 9)
        solve = MinJerkOpt(head, tail, 1)
        solve.generate(torch.empty(9, 3, 0), duration[:, None])
        curve = solve.get_traj()
        for t, expected in ((duration * 0, head), (duration, tail)):
            actual = torch.stack(curve.sample(t)[:3], -1)
            torch.testing.assert_close(actual, expected, atol=.0005, rtol=.0001)
        t = .4 * duration
        h = .001
        numerical = (curve.sample(t+h)[2] - curve.sample(t-h)[2]) / (2*h)
        torch.testing.assert_close(curve.sample(t)[3], numerical, rtol=.002, atol=.025)

    def test_tilt_is_yaw_invariant(self):
        angle = torch.tensor([0., .2, 1., 2.5])
        q = torch.zeros(4, 4)
        q[:, 0], q[:, 3] = torch.cos(angle / 2), torch.sin(angle / 2)
        torch.testing.assert_close(quat_to_ang_between_z_body_and_z_world(q), torch.zeros_like(angle))
        q[:, 1], q[:, 3] = q[:, 3].clone(), 0
        torch.testing.assert_close(quat_to_ang_between_z_body_and_z_world(q), angle)
