"""``task.cfg.num_workers``: the robosuite envs stepped in subprocesses give what the same envs give in this process.

Real robosuite (MuJoCo, CPU): PickPlaceCan, a short horizon so the auto-reset runs."""

import numpy as np
import pytest
import torch

pytest.importorskip("robosuite")

from my_project.tasks.robosuite_tasks import RobosuiteCanCfg, RobosuiteTaskEnv, make_robosuite_env, obs_row  # noqa: E402

HORIZON = 4


def _cfg(num_envs: int, num_workers: int, seed: int = 7) -> RobosuiteCanCfg:
    cfg = RobosuiteCanCfg()
    cfg.scene.num_envs = num_envs
    cfg.num_workers = num_workers
    cfg.seed = seed
    cfg.horizon = HORIZON
    return cfg


def _actions(steps: int, num_envs: int) -> list:
    rng = np.random.default_rng(0)
    return [torch.as_tensor(rng.uniform(-0.3, 0.3, size=(num_envs, 7)), dtype=torch.float32) for _ in range(steps)]


def _rollout(env: RobosuiteTaskEnv, actions: list) -> list:
    out = [env._get_observations()["policy"].cpu().numpy().copy()]
    for a in actions:
        obs, reward, terminated, truncated, _ = env.step(a)
        out.append((obs["policy"].cpu().numpy().copy(), reward.cpu().numpy().copy(),
                    terminated.cpu().numpy().copy(), truncated.cpu().numpy().copy()))
    return out


def _same(a: list, b: list) -> None:
    assert len(a) == len(b)
    np.testing.assert_array_equal(a[0], b[0])
    for x, y in zip(a[1:], b[1:]):
        for u, v in zip(x, y):
            np.testing.assert_array_equal(u, v)


def test_a_workers_env_steps_exactly_as_the_same_env_seeded_alike_in_this_process():
    cfg = _cfg(num_envs=1, num_workers=1)
    np.random.seed(cfg.seed)
    worker_seed = int(np.random.randint(0, 2**31 - 1, size=1)[0])  # what the env draws for its one worker
    env = RobosuiteTaskEnv(cfg)
    try:
        actions = _actions(3, 1)  # inside the horizon: no reset
        got = _rollout(env, actions)
    finally:
        env.close()
    np.random.seed(worker_seed)
    local = make_robosuite_env(cfg)
    raw = local.reset()
    want = [obs_row(local, raw, cfg.obs_keys)[None]]
    for a in actions:
        raw, _, _, _ = local.step(a[0].numpy())
        want.append(obs_row(local, raw, cfg.obs_keys)[None])
    local.close()
    for g, w in zip([got[0]] + [x[0] for x in got[1:]], want):
        np.testing.assert_allclose(g, w, rtol=0, atol=1e-6)


def test_two_pooled_envs_with_one_seed_give_the_same_episodes_through_the_auto_reset():
    actions = _actions(2 * HORIZON + 1, 5)
    runs = []
    for _ in range(2):
        env = RobosuiteTaskEnv(_cfg(num_envs=5, num_workers=2))
        try:
            runs.append(_rollout(env, actions))
        finally:
            env.close()
    _same(runs[0], runs[1])
    assert runs[0][HORIZON][3].all()  # every env truncated at the horizon, then reset in its worker


def test_the_blocks_cover_every_env_once_and_a_partial_reset_reaches_only_its_envs():
    env = RobosuiteTaskEnv(_cfg(num_envs=5, num_workers=2))
    try:
        assert env._pool.starts == [0, 3] and env._pool.sizes == [3, 2]
        env.step(_actions(1, 5)[0])
        before = env._get_observations()["policy"].cpu().numpy().copy()
        env._reset_idx(torch.tensor([1, 4]))
        after = env._get_observations()["policy"].cpu().numpy()
        np.testing.assert_array_equal(after[[0, 2, 3]], before[[0, 2, 3]])
        assert not np.array_equal(after[[1, 4]], before[[1, 4]])
        assert env.episode_length_buf.tolist() == [1, 0, 1, 1, 0]
    finally:
        env.close()


def test_an_unseeded_full_reset_draws_the_workers_seeds_from_this_processs_generator():
    env = RobosuiteTaskEnv(_cfg(num_envs=4, num_workers=2))
    try:
        state = np.random.get_state()
        first = env.reset()[0]["policy"].cpu().numpy().copy()
        np.random.set_state(state)
        again = env.reset()[0]["policy"].cpu().numpy().copy()
        other = env.reset()[0]["policy"].cpu().numpy().copy()
    finally:
        env.close()
    np.testing.assert_array_equal(first, again)
    assert not np.array_equal(first, other)


@pytest.mark.parametrize("workers", [-1, 3])
def test_num_workers_outside_zero_to_num_envs_is_refused(workers):
    with pytest.raises(ValueError, match="num_workers"):
        RobosuiteTaskEnv(_cfg(num_envs=2, num_workers=workers))
