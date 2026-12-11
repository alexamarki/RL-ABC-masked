#!/usr/bin/env python3
"""Sequential experiments with the edited original sb_train.py.

Creates an independent per-algorithm/per-seed directory, so old models, CSV
files, and TensorBoard logs are never overwritten. An episode counter in the
patched sb_train.py stops each run after its target number of episodes.
"""

from __future__ import annotations

import argparse
import copy
from datetime import datetime
import json
import subprocess
import sys
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser(description='Run masked SB3 RL-ABC experiments')
    p.add_argument('--algo', choices=('ALL','DDPG','PPO','SAC'), default='ALL')
    p.add_argument('--seeds', nargs='+', type=int, default=[42,123,777])
    p.add_argument('--target-episodes', type=int, default=6000)
    p.add_argument('--max-timesteps', type=int, default=160000)
    p.add_argument('--config', type=Path, default=Path('config.json'))
    p.add_argument('--output-root', type=Path, default=Path('masked_training_runs'))
    p.add_argument('--device', choices=('auto','cpu','mps','cuda'), default='auto')
    p.add_argument('--n-steps', type=int, default=256)
    p.add_argument('--n-epochs', type=int, default=10)
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--save-freq', type=int, default=10000)
    p.add_argument('--dry-run', action='store_true')
    return p.parse_args()


def main():
    args = parse_args()
    if args.target_episodes < 1 or args.max_timesteps < 1:
        raise ValueError('Episode target and timestep cap must be positive')
    repo = Path(__file__).resolve().parent
    if 'RLABC MASKED SB3 INPLACE V1' not in (repo/'sb_train.py').read_text(encoding='utf-8'):
        raise RuntimeError('Apply install_inplace.py to the original sb_train.py first')
    cfg=json.loads(args.config.read_text(encoding='utf-8'))
    algos=('DDPG','PPO','SAC') if args.algo=='ALL' else (args.algo,)
    root=args.output_root.resolve()/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    planned=[]
    for algo in algos:
        for seed in args.seeds:
            run=root/f'{algo.lower()}_{seed}'
            # Each run gets a copy of the original config. We only redirect
            # log/output files; simulation physics and masks are unchanged.
            private_cfg=copy.deepcopy(cfg)
            private_cfg.setdefault('logging', {})['results_path']=str(run/'elegant_results/')
            private_cfg['logging']['logger_file_name']=str(run/'terminal_events.csv')
            planned.append((algo,seed,run,private_cfg))
    for algo,seed,run,_ in planned:
        print(f'{algo} seed={seed} -> {run}', flush=True)
    if args.dry_run:
        print('DRY RUN: no environment created, no files changed')
        return

    root.mkdir(parents=True,exist_ok=False)
    for algo,seed,run,private_cfg in planned:
        run.mkdir(parents=True,exist_ok=False)
        (run/'elegant_results').mkdir()
        cfg_path=run/'config.json'
        cfg_path.write_text(json.dumps(private_cfg,indent=2),encoding='utf-8')
        command=[
            sys.executable, str(repo/'sb_train.py'),
            '--config', str(cfg_path), '--algo', algo, '--seed',str(seed),
            '--mode', 'train', '--total-timesteps',str(args.max_timesteps),
            '--target-episodes',str(args.target_episodes),
            '--models-dir',str(run/'models'), '--log-dir',str(run/'sb_logs'),
            '--episode-log',str(run/'episode_metrics.csv'),
            '--device',args.device, '--batch-size',str(args.batch_size),
            '--n-steps',str(args.n_steps), '--n-epochs',str(args.n_epochs),
            '--save-freq',str(args.save_freq),
        ]
        (run/'command.txt').write_text(' '.join(command)+'\n',encoding='utf-8')
        log_path=run/'console.log'
        print(f'\n--- Starting {algo} seed {seed} ---', flush=True)
        # A subprocess isolates each seed and its Elegant runtime resources.
        with log_path.open('w',encoding='utf-8') as log:
            process=subprocess.Popen(command,cwd=repo,stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT,text=True,bufsize=1)
            for line in process.stdout:
                print(line,end='',flush=True)
                log.write(line)
            status=process.wait()
        if status != 0:
            raise SystemExit(f'{algo} seed {seed} failed (exit={status}); see {log_path}')
        metrics=run/'episode_metrics.csv'
        if not metrics.exists():
            raise RuntimeError(f'Missing episode log: {metrics}')
        # Avoid importing pandas just for a one-line episode-count validation.
        import csv
        with metrics.open(newline='',encoding='utf-8') as f:
            last=None
            for last in csv.DictReader(f):
                pass
        if last is None or int(last['episode']) < args.target_episodes:
            raise RuntimeError(f'{algo} seed {seed} stopped below episode target; see {metrics}')
        print(f'Completed {algo} seed {seed}: {last["episode"]} episodes',flush=True)
    print(f'All experiments complete. Results: {root}')


if __name__=='__main__':
    main()
