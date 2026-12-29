#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Optional PPO diagnostics for a NEW UNFROZEN experiment (NOT existing 20 checkpoints).

Requires sb3_contrib and stable_baselines3, otherwise import raises RuntimeError.
Use in a COPY of a training runner on TRAIN routes only; never modify frozen V2
training or held-out test scripts after their checksums were committed.

from ppo_trace_hook_DIAGNOSTIC_ONLY import TracedMaskablePPO, RewardAndMaskTrace
model = TracedMaskablePPO('MlpPolicy', env, ..., trace_dir='separate_diagnostic/metrics')
model.learn(total_timesteps=57600, callback=RewardAndMaskTrace('separate_diagnostic/metrics'), use_masking=True)

Original model's train() is executed unmodified; this class only writes logs
AFTER optimizer updates. It has not been exercised with your Windows SB3 build.
"""
from __future__ import annotations
import csv
from pathlib import Path
import time
import numpy as np
try:
    from sb3_contrib import MaskablePPO
    from stable_baselines3.common.callbacks import BaseCallback
except ImportError as e:
    raise RuntimeError('This optional hook requires sb3-contrib and stable-baselines3') from e

COLS=('timesteps','optimizer_updates','elapsed_wall_s','policy_gradient_loss',
      'value_loss','entropy_loss','approx_kl','clip_fraction','explained_variance',
      'total_loss','learning_rate')
MAP={'policy_gradient_loss':'train/policy_gradient_loss',
     'value_loss':'train/value_loss','entropy_loss':'train/entropy_loss',
     'approx_kl':'train/approx_kl','clip_fraction':'train/clip_fraction',
     'explained_variance':'train/explained_variance','total_loss':'train/loss',
     'learning_rate':'train/learning_rate'}


def append_row(path,fields,row):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    is_new=not path.exists()
    with path.open('a',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore')
        if is_new:w.writeheader()
        w.writerow(row)


class TracedMaskablePPO(MaskablePPO):
    """Optional experimental subclass, never loaded by formal frozen trainer."""
    def __init__(self,*args,trace_dir,**kwargs):
        self._trace_dir=Path(trace_dir)
        if self._trace_dir.exists() and any(self._trace_dir.iterdir()):
            raise FileExistsError('Refusing to overwrite previous diagnostic traces')
        self._start_trace=time.perf_counter()
        super().__init__(*args,**kwargs)

    def train(self):
        super().train() # Native PPO algorithm, including its optimizer and masking.
        recorded=self.logger.name_to_value
        row={'timesteps':self.num_timesteps,'optimizer_updates':self._n_updates,
             'elapsed_wall_s':time.perf_counter()-self._start_trace}
        for key,source in MAP.items():
            val=recorded.get(source)
            try:row[key]=float(val)
            except (ValueError,TypeError):row[key]=''
        append_row(self._trace_dir/'optimizer_updates.csv',COLS,row)


class RewardAndMaskTrace(BaseCallback):
    """Rollout-mean per-agent reward and true completed SUMO episode return."""
    def __init__(self,trace_dir):
        super().__init__()
        self._dir=Path(trace_dir)
        self._acc_reward=0.;self._steps=0;self._single=0
        self._episode_sum=0.;self._episode_count=0
        self._start=time.perf_counter()

    def _on_step(self)->bool:
        rewards=np.asarray(self.locals.get('rewards',[]),dtype=float)
        if rewards.size==0:return True
        self._acc_reward+=float(rewards.sum());self._steps+=rewards.size
        self._episode_sum+=float(rewards.sum())
        mask=self.locals.get('action_masks')
        if mask is not None:
            m=np.asarray(mask,dtype=bool)
            if m.ndim==2:self._single+=int(np.sum(m.sum(axis=1)==1))
        dones=np.asarray(self.locals.get('dones',[]),dtype=bool)
        if dones.size and bool(np.all(dones)):
            self._episode_count+=1
            append_row(self._dir/'completed_episode_returns.csv',
                       ('timesteps','episode','episode_team_return','wall_s'),
                       {'timesteps':self.num_timesteps,'episode':self._episode_count,
                        'episode_team_return':self._episode_sum,
                        'wall_s':time.perf_counter()-self._start})
            self._episode_sum=0.
        return True

    def _on_rollout_end(self):
        append_row(self._dir/'rollouts.csv',
                   ('timesteps','rollout_mean_reward','one_choice_frac','completed_episodes'),
                   {'timesteps':self.num_timesteps,
                    'rollout_mean_reward':self._acc_reward/self._steps if self._steps else '',
                    'one_choice_frac':self._single/self._steps if self._steps else '',
                    'completed_episodes':self._episode_count})
        self._acc_reward=0.;self._steps=0;self._single=0
