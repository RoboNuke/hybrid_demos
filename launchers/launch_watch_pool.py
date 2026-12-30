"""Submit one SLURM job running ``scripts/watch_pool.py``: a pool of short-lived watchers over many runs.

    python launchers/launch_watch_pool.py --runs 'runs/<project>/<group glob>' [...] --eval_config F \
        --name NAME [--cpus_per_eval K] [--max_parallel P] [--max_steps_per_eval N] [--out_name O] \
        [--dry_run] [a.b.c=value ...]

The job's resources are the eval config chain's ``hpc`` section with the CLI's ``hpc.*`` overrides, as for the
package's ``launch_watch`` (``hpc.cpus`` is the pool's CPUs: ``hpc.cpus / K`` watchers at once unless
``--max_parallel``); every other override is passed to each watcher. Job ``watchpool_{NAME}``, logs
``{hpc.exp_log_dir}/watch_pool/watchpool_{NAME}_%j.out/.err``, each watcher's own log under
``exp_logs/watch_pool/<job id>/``. Submits only; the pool's behaviour is ``my_project/watch_pool.py``'s docstring.

Built from the package's submit helpers (``robonuke_rl_core.hpc.submit``): the package has no pool launcher, so this
one stays a thin wrapper around them.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from robonuke_rl_core.hpc import submit as S
from robonuke_rl_core.hpc.launch_train import package_root, project_root

POOL_SCRIPT = "scripts/watch_pool.py"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", required=True, help="run group directories or glob patterns (quoted)")
    parser.add_argument("--eval_config", required=True)
    parser.add_argument("--name", required=True, help="the job's name: watchpool_{NAME}")
    parser.add_argument("--cpus_per_eval", type=int, default=0, help="0: every CPU of the job (hpc.cpus)")
    parser.add_argument("--max_parallel", type=int, default=1)
    parser.add_argument("--max_steps_per_eval", type=int, default=4)
    parser.add_argument("--out_name", default=None)
    parser.add_argument("--dry_run", action="store_true")
    args, overrides = parser.parse_known_args(argv)
    try:
        S.reject_reserved_overrides(overrides)
        forwarded = S.forwarded(overrides)
        eval_path = Path(args.eval_config)
        if not eval_path.is_file():
            raise S.SubmitError(f"--eval_config {eval_path} is not a file")
        eval_config = S.read_submit_config(eval_path, overrides)
        S.preflight([eval_config], dry_run=args.dry_run)
        hpc = eval_config.hpc
        if not args.cpus_per_eval:
            args.cpus_per_eval = hpc.cpus
        if hpc.cpus < args.cpus_per_eval:
            raise S.SubmitError(f"hpc.cpus {hpc.cpus} < --cpus_per_eval {args.cpus_per_eval}: no watcher would fit")
        slots = hpc.cpus // args.cpus_per_eval
        if args.max_parallel > slots:
            raise S.SubmitError(f"--max_parallel {args.max_parallel}: hpc.cpus {hpc.cpus} holds {slots} blocks of "
                                f"{args.cpus_per_eval}")
        S.check_group(args.name, "--name")
        project_dir = project_root()
        if not (project_dir / POOL_SCRIPT).is_file():
            raise S.SubmitError(f"{POOL_SCRIPT} is not a file under {project_dir}: run from the project root")
        pool_argv = ["--runs", *args.runs, "--eval_config", str(eval_path), "--cpus_per_eval", str(args.cpus_per_eval),
                     "--max_steps_per_eval", str(args.max_steps_per_eval)]
        if args.max_parallel:
            pool_argv += ["--max_parallel", str(args.max_parallel)]
        if args.out_name:
            pool_argv += ["--out_name", args.out_name]
        pool_argv += forwarded
        name = f"watchpool_{args.name}"
        out_path, err_path = S.log_paths(hpc, "watch_pool", name, create=not args.dry_run)
        sbatch = S.sbatch_command(
            hpc=hpc, job_name=name, out_path=out_path, err_path=err_path,
            env=S.job_env(hpc, package_root=package_root(), project_root=project_dir),
            argv=S.python_command(hpc, POOL_SCRIPT, pool_argv),
        )
        ok, detail = S.run_sbatch(sbatch, dry_run=args.dry_run)
        status = ("dry_run" if args.dry_run else "submitted") if ok else "failed"
        print(f"[launch] {name}: {args.max_parallel or slots} watcher(s) of {args.cpus_per_eval} CPUs on "
              f"{hpc.partitions} ({hpc.cpus} CPUs, {hpc.mem}, {hpc.time})", flush=True)
        return S.report([S.Submission(name, eval_path, status, "" if ok else detail)])
    except S.SubmitError as exc:
        print(f"[launch] error: {exc}", flush=True)
        return 2


if __name__ == "__main__":
    sys.exit(main())
