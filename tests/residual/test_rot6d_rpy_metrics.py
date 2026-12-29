"""residual/{roll,pitch,yaw} for a rot6d action: the residual rotation R_base^T R_sent (the base target's frame) as
|roll|, |pitch|, |yaw| in degrees, beside residual/rot_deg."""

import math

import torch

from my_project.wrappers.pose_math import euler_rpy, mat_to_rot6d
from my_project.wrappers.residual_policy.base_policy import BasePolicy


def test_rot6d_correction_logs_tool_frame_rpy():
    torch.manual_seed(0)
    R_base = euler_rpy(torch.rand(4, 3) * 2 - 1)
    delta = torch.tensor([0.1, -0.2, 0.05])
    R_sent = R_base @ euler_rpy(delta.expand(4, 3))  # the residual in the base target's own frame
    pos = torch.zeros(4, 3)
    base = torch.cat((pos, mat_to_rot6d(R_base), torch.ones(4, 1)), dim=-1)
    sent = torch.cat((pos, mat_to_rot6d(R_sent), torch.ones(4, 1)), dim=-1)
    policy = BasePolicy.__new__(BasePolicy)
    policy.layout = {"pos": slice(0, 3), "rot6d": slice(3, 9)}
    metrics = {}
    policy._log_correction(metrics, sent, base)
    for name, value in zip(("roll", "pitch", "yaw"), delta.abs()):
        torch.testing.assert_close(metrics[f"residual/{name}"], torch.full((4,), math.degrees(value)), atol=1e-4, rtol=0)
    assert "residual/rot_deg" in metrics and "residual/rx" not in metrics
