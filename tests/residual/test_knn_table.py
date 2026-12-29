"""residual_noise.knn_table: the features (one definition, offline and online), the table build, the multilinear
interpolation and the config checks."""

import math

import pytest
import torch

from my_project.cfg import KnnTableNoiseCfg, ResidualNoiseCfg
from my_project.wrappers.residual_policy.knn_table import KnnTableSource, build_table, check_feature_spec, compute_features

POINTS = {"eef_a": {"pos": [0, 3]}, "eef_b": {"pos": [3, 6]}, "obj": {"pos": [6, 9]}, "goal": {"const": [1.0, 0.0, 0.0]}}
FEATURES = [{"name": "eef_obj", "type": "min_distance", "a": ["eef_a", "eef_b"], "b": "obj"},
            {"name": "obj_goal", "type": "distance", "a": "obj", "b": "goal"}]


def test_features_closest_eef_and_constant_goal():
    obs = torch.zeros(1, 10)
    obs[0, 0:3] = torch.tensor([3.0, 0.0, 0.0])  # eef_a 3 from obj
    obs[0, 3:6] = torch.tensor([0.0, 2.0, 0.0])  # eef_b 2 from obj (the closer)
    f = compute_features(obs, POINTS, FEATURES)
    torch.testing.assert_close(f, torch.tensor([[2.0, 1.0]]))


def test_offset_in_an_orientation_frame():
    # a 90 deg yaw (wxyz): the offset (1, 0, 0) in that frame is (0, 1, 0) in the world
    points = {"p": {"pos": [0, 3], "offset": [1.0, 0.0, 0.0], "quat": [3, 7], "quat_order": "wxyz"}, "o": {"const": [0.0, 0.0, 0.0]}}
    obs = torch.tensor([[0.0, 0.0, 0.0, math.cos(math.pi / 4), 0.0, 0.0, math.sin(math.pi / 4)]])
    from my_project.wrappers.residual_policy.knn_table import _point

    torch.testing.assert_close(_point(points["p"], obs), torch.tensor([[0.0, 1.0, 0.0]]), atol=1e-6, rtol=0)


def _table_source(values, lo, hi):
    return KnnTableSource({"points": POINTS, "features": FEATURES, "values": values, "lo": torch.tensor(lo),
                           "hi": torch.tensor(hi)}, "cpu")


def _obs_at(eef_obj, obj_goal):
    # obj at (1 - obj_goal, 0, 0): obj_goal from the goal; eef_a eef_obj above it, eef_b far away
    n = len(eef_obj)
    obs = torch.zeros(n, 10)
    obs[:, 6] = 1.0 - obj_goal
    obs[:, 0] = 1.0 - obj_goal
    obs[:, 2] = eef_obj
    obs[:, 3:6] = 100.0
    return obs


def test_bilinear_interpolation_is_exact_for_a_bilinear_table_and_clamps_outside():
    # values = 1 + 2 x + 3 y + 4 x y on a 5 x 7 grid over [0, 1] x [0, 2]: bilinear interpolation reproduces it exactly
    gx, gy = torch.linspace(0, 1, 5), torch.linspace(0, 2, 7)
    X, Y = torch.meshgrid(gx, gy, indexing="ij")
    f = lambda x, y: 1 + 2 * x + 3 * y + 4 * x * y  # noqa: E731
    values = torch.stack([f(X, Y), 2 * f(X, Y)])  # two action dims
    source = _table_source(values, [0.0, 0.0], [1.0, 2.0])
    x, y = torch.tensor([0.13, 0.5, 0.99, 1.0]), torch.tensor([0.0, 1.37, 1.9, 2.0])
    s = source.s(_obs_at(x, y))
    torch.testing.assert_close(s[:, 0], f(x, y), atol=1e-5, rtol=0)
    torch.testing.assert_close(s[:, 1], 2 * f(x, y), atol=1e-5, rtol=0)
    # past the range (both features above their grid's top): the corner's value
    s_out = source.s(_obs_at(torch.tensor([5.0]), torch.tensor([7.0])))
    torch.testing.assert_close(s_out[:, 0], f(torch.tensor([1.0]), torch.tensor([2.0])), atol=1e-5, rtol=0)


def test_build_table_grid_value_is_the_std_of_the_k_nearest():
    torch.manual_seed(0)
    feats = torch.rand(2000, 2)
    residual = torch.randn(2000, 3) * (0.1 + feats[:, :1])  # the spread grows with feature 0
    table = build_table(feats, residual, k=50, grid=[4, 3], scale_features=False)
    assert table["values"].shape == (3, 4, 3)
    # the grid point (lo0, lo1): the 50 nearest frames' residual std, per dim
    lo = table["lo"].double()
    d = ((feats.double() - lo) ** 2).sum(1)
    near = d.argsort()[:50]
    torch.testing.assert_close(table["values"][:, 0, 0].double(), residual[near].double().std(0, unbiased=False),
                               atol=1e-5, rtol=1e-5)
    # the spread follows feature 0
    assert table["values"][0, -1, 1] > 2 * table["values"][0, 0, 1]


def test_spec_checks():
    check_feature_spec(POINTS, FEATURES, obs_width=10)
    with pytest.raises(ValueError, match="run past"):
        check_feature_spec(POINTS, FEATURES, obs_width=8)
    with pytest.raises(ValueError, match="not in"):
        check_feature_spec(POINTS, [{"name": "x", "type": "distance", "a": "nope", "b": "obj"}])
    with pytest.raises(ValueError, match="exactly one of pos / const"):
        check_feature_spec({"p": {"pos": [0, 3], "const": [0, 0, 0]}}, [{"name": "c", "type": "obs", "column": 0}])


def test_config_needs_a_path_and_a_grid_per_feature():
    rn = ResidualNoiseCfg(mode="knn_table", knn_table=KnnTableNoiseCfg(points=POINTS, features=FEATURES, grid=[10, 10]))
    with pytest.raises(ValueError, match="knn_table.path"):
        rn.validate(None)
    rn.knn_table.path = "t.pt"
    rn.validate(None)
    rn.knn_table.grid = [10]
    with pytest.raises(ValueError, match="one number >= 2 per feature"):
        rn.validate(None)
