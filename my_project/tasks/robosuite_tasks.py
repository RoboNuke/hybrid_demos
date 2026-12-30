"""ResFiT's robosuite tasks (robomimic Can and Square, DexMimicGen BoxCleanup, CanSort and Coffee) as their code builds
them, low-dim, behind the surface of an Isaac Lab ``DirectRLEnv`` so the package and the project wrappers take them
unchanged (``task.simulator: standalone``: Isaac Sim never starts).

ResFiT (resfit/dexmg/environments/dexmg.py at their commit 66262b0) makes every task with
``robosuite.make(env_name, robots=ENV_ROBOTS[env_name], controller_configs=load_composite_controller_config(robot=robots[0]),
control_freq=20, horizon=<the task's>, ...)``, a composite controller's ``ik_input_ref_frame`` set to ``world``, and
robosuite 1.5.1's defaults otherwise (sparse reward, ``reward_shaping`` off); an episode is terminated on success and
truncated at the horizon. Theirs observes cameras and the robot state (:data:`ROBOT_KEYS`); this one observes the same
robot state then the objects' (which theirs saw only through the cameras):

* ``object`` -- robosuite's ``object-state`` (robomimic's low-dim ``object``: Can's and Square's object poses and their
  poses relative to the gripper), as the robomimic low-dim datasets store it;
* ``object_joints`` -- the DexMimicGen tasks publish no object observable: the position of every joint that is not the
  robot's or its grippers' (a free object's position and quaternion, an articulated part's angle), read from the sim, so
  a recorded MuJoCo state gives exactly what the env gives (``my_project/demos/robomimic_hdf5.py`` replays them);
* ``can_colour`` -- TwoArmCanSortRandom's can colour, 1 red / 0 blue: which bin counts as success, drawn per episode
  (theirs saw the colour through the cameras; nothing else in the low-dim observation tells it).

Each of the ``scene.num_envs`` envs is its own robosuite env, stepped one after another on the CPU; the tensors in and out
live on ``device``. ``num_workers`` > 0 splits the envs into that many contiguous blocks, each stepped in its own
subprocess (spawned), side by side; each worker's NumPy generator is seeded from this process's at construction, at
``seed`` and at every unseeded full ``reset``. Like a Direct env: ``step`` returns ``({"policy": obs}, reward, terminated, truncated, extras)``
with the finished envs already reset (same-step auto-reset: the returned observation of a finished env is its next
episode's first), ``episode_length_buf`` counts each env's steps (0 right after a reset), ``_reset_idx`` is the only
reset, and ``_get_observations`` / ``cfg.observation_space`` are the hook points ``my_project/envhooks.py`` uses.
``extras["episode_metrics_to_log"]["episode/success"]`` holds each env's last episode outcome (read only for the envs
that finished this step).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Sequence

import gymnasium as gym
import numpy as np
import torch
from isaaclab.utils import configclass

__all__ = [
    "RobosuiteTaskCfg", "RobosuiteCanCfg", "RobosuiteSquareCfg", "RobosuiteBoxCleanupCfg", "RobosuiteCanSortCfg",
    "RobosuiteCoffeeCfg", "RobosuiteTaskEnv", "make_robosuite_env", "obs_row", "ROBOT_KEYS",
]

#: ResFiT's robot state per robot layout (dexmg.py _get_expected_low_dim_keys)
ROBOT_KEYS = {
    "panda_single": ["robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos"],
    "panda_two_arm": ["robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos",
                      "robot1_eef_pos", "robot1_eef_quat", "robot1_gripper_qpos"],
    "humanoid": ["robot0_right_eef_pos", "robot0_right_eef_quat", "robot0_right_gripper_qpos",
                 "robot0_left_eef_pos", "robot0_left_eef_quat", "robot0_left_gripper_qpos"],
}
#: the repo root: a relative controller_config is read from it
_REPO = Path(__file__).resolve().parents[2]
#: joints of the robot, its grippers and its mount: everything else is the scene's
_ROBOT_JOINT_PREFIXES = ("robot", "gripper", "mount")


def _object_joint_slices(sim) -> List[slice]:
    """The qpos slices of every joint that is not the robot's (in model order)."""
    model = sim.model
    widths = {0: 7, 1: 4, 2: 1, 3: 1}  # mjJNT_FREE, BALL, SLIDE, HINGE
    out = []
    for j in range(model.njnt):
        name = model.joint_id2name(j)
        if name is not None and name.startswith(_ROBOT_JOINT_PREFIXES):
            continue
        start = int(model.jnt_qposadr[j])
        out.append(slice(start, start + widths[int(model.jnt_type[j])]))
    return out


def obs_row(env, obs: Dict[str, np.ndarray], keys: Sequence[str]) -> np.ndarray:
    """One robosuite env's observation row: ``keys`` from its observation dict (``object`` is robosuite's
    ``object-state``), ``object_joints`` from its sim (:func:`_object_joint_slices`)."""
    out = []
    for key in keys:
        if key == "object_joints":
            qpos = env.sim.data.qpos
            value = np.concatenate([qpos[s] for s in _object_joint_slices(env.sim)])
        elif key == "object":
            value = obs["object-state"]
        elif key == "can_colour":
            if getattr(env, "is_red", None) is None:
                raise ValueError(f"can_colour: {type(env).__name__} draws no can colour (TwoArmCanSortRandom's is_red)")
            value = float(env.is_red)
        else:
            value = obs[key]
        out.append(np.asarray(value, dtype=np.float32).reshape(-1))
    return np.concatenate(out)


def make_robosuite_env(cfg: "RobosuiteTaskCfg"):
    """One robosuite env as ResFiT's ``RobosuiteGymWrapper`` makes it (no cameras; the horizon is counted outside)."""
    import robosuite as suite
    from robosuite.controllers import load_composite_controller_config

    if cfg.import_module:
        import importlib

        importlib.import_module(cfg.import_module)  # registers the DexMimicGen envs
    robots = list(cfg.robots)
    if cfg.controller_config:
        path = Path(cfg.controller_config)
        controller = load_composite_controller_config(controller=str(path if path.is_absolute() else _REPO / path))
    else:
        controller = load_composite_controller_config(robot=robots[0])
    if "composite_controller_specific_configs" in controller:
        controller["composite_controller_specific_configs"]["ik_input_ref_frame"] = "world"
    return suite.make(
        env_name=cfg.env_name,
        robots=robots,
        controller_configs=controller,
        has_renderer=False,
        has_offscreen_renderer=False,
        use_camera_obs=False,
        use_object_obs=True,
        ignore_done=True,  # the horizon is counted by the batched env (episode_length_buf), as a Direct env does
        control_freq=int(cfg.control_freq),
        horizon=int(cfg.horizon),
        reward_shaping=False,
        lite_physics=bool(cfg.lite_physics),
    )


def _worker(conn, cfg: "RobosuiteTaskCfg", count: int, seed: int) -> None:
    """One subprocess of ``task.cfg.num_workers``: ``count`` robosuite envs, stepped one after another, NumPy's global
    generator seeded with ``seed``. Commands over ``conn``: ``("step", actions)`` -> ``(rows, reward, success)``;
    ``("reset", ids)`` -> rows of those envs; ``("seed", s)`` reseeds; ``("close", None)``. A failure is sent back as
    ``("error", traceback)`` and the worker exits."""
    import traceback

    try:
        np.random.seed(int(seed))
        envs = [make_robosuite_env(cfg) for _ in range(count)]
        raw = [env.reset() for env in envs]
        keys = cfg.obs_keys

        def rows(ids):
            return np.stack([obs_row(envs[i], raw[i], keys) for i in ids])

        conn.send(("ok", (int(envs[0].action_dim), rows(range(count)))))
        while True:
            command, payload = conn.recv()
            if command == "step":
                reward = np.zeros(count, dtype=np.float32)
                success = np.zeros(count, dtype=bool)
                for i, env in enumerate(envs):
                    raw[i], r, _, _ = env.step(payload[i])
                    reward[i] = float(r)
                    success[i] = bool(env._check_success())
                conn.send(("ok", (rows(range(count)), reward, success)))
            elif command == "reset":
                for i in payload:
                    raw[i] = envs[i].reset()
                conn.send(("ok", rows(payload) if len(payload) else None))
            elif command == "seed":
                np.random.seed(int(payload))
                conn.send(("ok", None))
            elif command == "close":
                for env in envs:
                    env.close()
                conn.send(("ok", None))
                return
            else:
                raise ValueError(f"unknown command {command!r}")
    except BaseException:  # noqa: BLE001 -- every failure goes back to the main process, which raises it
        try:
            conn.send(("error", traceback.format_exc()))
        except Exception:  # noqa: BLE001
            pass


class _WorkerPool:
    """``task.cfg.num_workers`` subprocesses, each owning a contiguous block of the envs (:func:`_worker`)."""

    def __init__(self, cfg: "RobosuiteTaskCfg", num_envs: int, num_workers: int, seeds: np.ndarray) -> None:
        import multiprocessing as mp

        ctx = mp.get_context("spawn")  # never fork a process that holds CUDA
        sizes = [len(b) for b in np.array_split(np.arange(num_envs), num_workers)]
        self.starts = np.cumsum([0] + sizes[:-1]).tolist()
        self.sizes = sizes
        self.conns, self.procs = [], []
        for size, seed in zip(sizes, seeds):
            parent, child = ctx.Pipe()
            proc = ctx.Process(target=_worker, args=(child, cfg, size, int(seed)), daemon=True)
            proc.start()
            child.close()
            self.conns.append(parent)
            self.procs.append(proc)
        first = self._gather(range(num_workers))
        self.action_dim = first[0][0]
        self.rows = np.concatenate([r for _, r in first])

    def _gather(self, workers) -> list:
        out = []
        for w in workers:
            status, payload = self.conns[w].recv()
            if status != "ok":
                raise RuntimeError(f"robosuite worker {w} failed:\n{payload}")
            out.append(payload)
        return out

    def step(self, actions: np.ndarray):
        for w, conn in enumerate(self.conns):
            conn.send(("step", actions[self.starts[w]:self.starts[w] + self.sizes[w]]))
        parts = self._gather(range(len(self.conns)))
        self.rows = np.concatenate([p[0] for p in parts])
        return np.concatenate([p[1] for p in parts]), np.concatenate([p[2] for p in parts])

    def reset(self, ids: Sequence[int]) -> None:
        by_worker: Dict[int, List[int]] = {}
        for i in ids:
            w = int(np.searchsorted(self.starts, i, side="right")) - 1
            by_worker.setdefault(w, []).append(i)
        for w, global_ids in by_worker.items():
            self.conns[w].send(("reset", [i - self.starts[w] for i in global_ids]))
        for w, rows in zip(by_worker, self._gather(by_worker)):
            self.rows[by_worker[w]] = rows

    def seed(self, seeds: np.ndarray) -> None:
        for conn, seed in zip(self.conns, seeds):
            conn.send(("seed", int(seed)))
        self._gather(range(len(self.conns)))

    def close(self) -> None:
        for conn in self.conns:
            try:
                conn.send(("close", None))
                conn.recv()
            except (EOFError, BrokenPipeError, OSError):
                pass
        for proc in self.procs:
            proc.join(timeout=10)
            if proc.is_alive():
                proc.terminate()
        self.conns, self.procs = [], []


@configclass
class RobosuiteSceneCfg:
    num_envs: int = 1


@configclass
class RobosuiteTaskCfg:
    seed: int = 42
    scene: RobosuiteSceneCfg = RobosuiteSceneCfg()
    #: the robosuite env (``robosuite.make``'s env_name)
    env_name: str = "PickPlaceCan"
    #: its robots (ResFiT's ENV_ROBOTS)
    robots: List[str] = ["Panda"]
    #: a module to import before making it ("dexmimicgen" registers the DexMimicGen envs; "" none)
    import_module: str = ""
    #: a robosuite composite controller JSON (absolute, or relative to the repo root); "" the first robot's default
    controller_config: str = ""
    #: steps per episode (ResFiT's horizon for the task): truncated after it
    horizon: int = 200
    #: control steps per second
    control_freq: int = 20
    #: robosuite's lite_physics (ResFiT leaves robosuite 1.5.1's default, True)
    lite_physics: bool = True
    #: the observation's terms, in order (module docstring)
    obs_keys: List[str] = ROBOT_KEYS["panda_single"] + ["object"]
    #: end the episode on the step the task succeeds (ResFiT: terminated = reward == 1)
    terminate_on_success: bool = True
    #: subprocesses stepping the envs side by side (contiguous blocks, at most scene.num_envs); 0 steps every env in this
    #: process, one after another
    num_workers: int = 0
    #: the observation's width (checked against obs_keys at the env's first reset)
    observation_space: int = 23
    action_space: int = 7
    state_space: int = 0


@configclass
class RobosuiteCanCfg(RobosuiteTaskCfg):
    pass


@configclass
class RobosuiteSquareCfg(RobosuiteTaskCfg):
    env_name: str = "NutAssemblySquare"
    horizon: int = 300


@configclass
class RobosuiteBoxCleanupCfg(RobosuiteTaskCfg):
    env_name: str = "TwoArmBoxCleanup"
    robots: List[str] = ["PandaDexRH", "PandaDexLH"]
    import_module: str = "dexmimicgen"
    horizon: int = 300
    obs_keys: List[str] = ROBOT_KEYS["panda_two_arm"] + ["object_joints"]
    observation_space: int = 52
    action_space: int = 24


@configclass
class RobosuiteCanSortCfg(RobosuiteTaskCfg):
    env_name: str = "TwoArmCanSortRandom"
    robots: List[str] = ["GR1FixedLowerBody"]
    import_module: str = "dexmimicgen"
    horizon: int = 400
    obs_keys: List[str] = ROBOT_KEYS["humanoid"] + ["object_joints"]
    observation_space: int = 57
    action_space: int = 24


@configclass
class RobosuiteCoffeeCfg(RobosuiteTaskCfg):
    env_name: str = "TwoArmCoffee"
    robots: List[str] = ["GR1FixedLowerBody"]
    import_module: str = "dexmimicgen"
    horizon: int = 400
    obs_keys: List[str] = ROBOT_KEYS["humanoid"] + ["object_joints"]
    observation_space: int = 51
    action_space: int = 24


# MuJoCo runs these tasks, not Isaac Sim (the package's task.simulator: standalone); set after the classes, as
# configclass turns every class attribute into a field
for _cls in (RobosuiteTaskCfg, RobosuiteCanCfg, RobosuiteSquareCfg, RobosuiteBoxCleanupCfg, RobosuiteCanSortCfg, RobosuiteCoffeeCfg):
    _cls.SIMULATOR = "standalone"


class RobosuiteTaskEnv(gym.Env):
    """``scene.num_envs`` robosuite envs of one task as one batched, Direct-env-shaped env (module docstring)."""

    is_vector_env = True
    metadata = {"render_modes": [None]}

    def __init__(self, cfg: RobosuiteTaskCfg, render_mode: str | None = None, **kwargs: Any) -> None:
        self.cfg = cfg
        self.num_envs = int(cfg.scene.num_envs)
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.max_episode_length = int(cfg.horizon)
        self.step_dt = 1.0 / float(cfg.control_freq)
        self.render_mode = render_mode
        # robosuite 1.5.1 has no seed argument: its placement samplers draw from NumPy's global generator
        np.random.seed(int(cfg.seed))
        workers = int(cfg.num_workers)
        if workers < 0 or workers > self.num_envs:
            raise ValueError(f"task.cfg.num_workers is {workers}: 0 (this process) up to scene.num_envs ({self.num_envs})")
        self._pool: _WorkerPool | None = None
        if workers:
            # each worker's NumPy generator is seeded from this process's: a seeded run draws the same episodes
            self._pool = _WorkerPool(cfg, self.num_envs, workers, self._worker_seeds(workers))
            action_dim, width = self._pool.action_dim, int(self._pool.rows.shape[1])
        else:
            self.envs = [make_robosuite_env(cfg) for _ in range(self.num_envs)]
            self._raw = [env.reset() for env in self.envs]
            action_dim = int(self.envs[0].action_dim)
            width = int(obs_row(self.envs[0], self._raw[0], cfg.obs_keys).shape[0])
        if action_dim != int(cfg.action_space):
            self.close()
            raise ValueError(f"cfg.action_space is {cfg.action_space}; {cfg.env_name} takes {action_dim}")
        if int(cfg.observation_space) != width:
            self.close()
            raise ValueError(f"cfg.observation_space is {cfg.observation_space}; {list(cfg.obs_keys)} of {cfg.env_name} are {width} wide")
        self._configure_gym_env_spaces()
        self.actions = torch.zeros((self.num_envs, int(cfg.action_space)), device=self.device)
        self.episode_length_buf = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.reset_terminated = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.reset_time_outs = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.success = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self.extras: Dict[str, Any] = {}

    # ------------------------------------------------------------------ Direct-env surface
    def _configure_gym_env_spaces(self) -> None:
        from gymnasium.vector.utils import batch_space

        cfg = self.cfg
        self.single_observation_space = gym.spaces.Dict(
            {"policy": gym.spaces.Box(low=-np.inf, high=np.inf, shape=(int(cfg.observation_space),))}
        )
        if int(cfg.state_space):
            self.single_observation_space["critic"] = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(int(cfg.state_space),))
        self.single_action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(int(cfg.action_space),))
        self.observation_space = batch_space(self.single_observation_space, self.num_envs)
        self.action_space = batch_space(self.single_action_space, self.num_envs)
        self.state_space = self.single_observation_space["critic"] if int(cfg.state_space) else None

    @property
    def unwrapped(self) -> "RobosuiteTaskEnv":
        return self

    def seed(self, seed: int = -1) -> int:
        if seed is not None and seed >= 0:
            np.random.seed(int(seed))
            torch.manual_seed(int(seed))
            if self._pool is not None:
                self._pool.seed(self._worker_seeds(len(self._pool.conns)))
        return seed

    @staticmethod
    def _worker_seeds(count: int) -> np.ndarray:
        """``task.cfg.num_workers`` seeds drawn from this process's NumPy generator."""
        return np.random.randint(0, 2**31 - 1, size=count)

    def _get_observations(self) -> Dict[str, torch.Tensor]:
        if self._pool is not None:
            return {"policy": torch.as_tensor(self._pool.rows, dtype=torch.float32, device=self.device)}
        rows = np.stack([obs_row(env, o, self.cfg.obs_keys) for env, o in zip(self.envs, self._raw)])
        return {"policy": torch.as_tensor(rows, dtype=torch.float32, device=self.device)}

    def _reset_idx(self, env_ids: Sequence[int] | torch.Tensor) -> None:
        ids = env_ids.tolist() if torch.is_tensor(env_ids) else list(env_ids)
        if self._pool is not None:
            self._pool.reset(ids)
        else:
            for i in ids:
                self._raw[i] = self.envs[i].reset()
        if ids:
            index = torch.as_tensor(ids, dtype=torch.long, device=self.device)
            self.episode_length_buf[index] = 0

    def reset(self, seed: int | None = None, options: Dict[str, Any] | None = None):
        if seed is not None:
            self.seed(seed)
        elif self._pool is not None:
            # an unseeded full reset reseeds the workers from this process's generator, so they continue it (a resumed
            # run's restored NumPy state reaches them through the reset that follows it)
            self._pool.seed(self._worker_seeds(len(self._pool.conns)))
        self._reset_idx(range(self.num_envs))
        self.extras = {}
        return self._get_observations(), self.extras

    def step(self, action: torch.Tensor):
        action = torch.as_tensor(action, dtype=torch.float32, device=self.device).reshape(self.num_envs, -1)
        self.actions = action.clone()
        # sent as it is, as ResFiT's wrapper sends it: robosuite's controllers bound their own inputs, and its action_spec
        # is not every controller's range (GR1's finger joint targets reach 1.57 rad against a spec of +-1)
        sent = action.cpu().numpy()
        if self._pool is not None:
            reward, success = self._pool.step(sent)
        else:
            reward = np.zeros(self.num_envs, dtype=np.float32)
            success = np.zeros(self.num_envs, dtype=bool)
            for i, env in enumerate(self.envs):
                self._raw[i], r, _, _ = env.step(sent[i])
                reward[i] = float(r)
                success[i] = bool(env._check_success())
        self.episode_length_buf += 1
        success_t = torch.as_tensor(success, device=self.device)
        self.reset_terminated = success_t if self.cfg.terminate_on_success else torch.zeros_like(success_t)
        self.reset_time_outs = (self.episode_length_buf >= self.max_episode_length) & ~self.reset_terminated
        done = self.reset_terminated | self.reset_time_outs
        # an episode's outcome: did the task succeed on its last step (it ends there with terminate_on_success)
        self.success = torch.where(done, success_t.to(torch.float32), self.success)
        self.extras = {"episode_metrics_to_log": {"episode/success": self.success.clone()}}
        finished = done.nonzero(as_tuple=False).squeeze(-1)
        if finished.numel():
            self._reset_idx(finished)
        reward_t = torch.as_tensor(reward, device=self.device)
        return self._get_observations(), reward_t, self.reset_terminated.clone(), self.reset_time_outs.clone(), self.extras

    def render(self):
        return None

    def close(self) -> None:
        if getattr(self, "_pool", None) is not None:
            self._pool.close()
            self._pool = None
        for env in getattr(self, "envs", []):
            env.close()
