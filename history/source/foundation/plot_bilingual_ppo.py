#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""Bilingual, audit-conscious PPO/SUMO scientific figures (English + Russian).

Does not execute SUMO, train PPO, change frozen files, or invent missing training traces.
Requirements: python>=3.10; numpy, pandas, matplotlib.

Windows:
  .\.venv_plots\Scripts\python.exe tests\plot_bilingual_ppo.py --self-test
  .\.venv_plots\Scripts\python.exe tests\plot_bilingual_ppo.py --audit
  .\.venv_plots\Scripts\python.exe tests\plot_bilingual_ppo.py --run

From standalone ZIP, pass --project-root ..
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
import re
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib import font_manager

ARMS=('PPO-Q','PPO-QN','PPO-QP','PPO-QPN')
TRAIN_SEEDS=(11,22,33,44,55)
DEMAND_SEEDS=(73001,73002,73003,73004,73005)
PALETTE={'PPO-Q':'#2265a5','PPO-QN':'#0f887e','PPO-QP':'#cf772b','PPO-QPN':'#9b5194'}
NECESSARY_COLS={'variant','training_seed','test_demand_seed','arrived','teleports','cohort_completed','waiting_ranking_eligible'}
METRICS={
    'train/entropy_loss':'entropy_loss', 'train/policy_gradient_loss':'policy_gradient_loss',
    'train/value_loss':'value_loss', 'train/approx_kl':'approx_kl',
    'train/clip_fraction':'clip_fraction', 'train/explained_variance':'explained_variance',
    'rollout/ep_rew_mean':'episode_reward_mean','time/fps':'fps',
    'train/loss':'total_loss',
}
LABELS={
'en':{
 'gate_title':'Held-out test: operational eligibility (100 runs)',
 'gate_sub':'Green: 1,312 arrived, 1,200 cohort completed, zero teleports  |  Red: ineligible',
 'x_seed':'Training seed / test demand', 'eligible':'Eligible','ineligible':'Ineligible',
 'outcome_title':'Reliability across all held-out runs',
 'eligible_count':'Eligible runs (out of 25)', 'teleports':'Teleport events',
 'unfinished':'Unfinished vehicles', 'comp_title':'Completed cohort across all runs',
 'cohort_percent':'Cohort arrival rate (%)', 'lower_title':'All-run restricted scheduled-to-arrival time',
 'lower_y':'Restricted scheduled-to-arrival lower bound (s / scheduled cohort vehicle)',
 'lower_note':'Censored lower bound at 4,200 s; NOT waiting time. Teleport-influenced runs retained.',
 'waiting_title':'Waiting time on 19 fully eligible paired blocks (exploratory)',
 'waiting_y':'Mean waiting time (s / cohort vehicle)',
 'waiting_note':'Only 19/25 blocks; selection bias is possible. Not the official all-run ranking.',
 'factor_title':'Paired factorial contrasts (19 eligible blocks)',
 'effect_y':'Waiting-time contrast (s / vehicle)',
 'effect_labels':['Neighbor','Pressure','Interaction'],
 'factor_note':'Descriptive means. Sign < 0 indicates less waiting. No confirmatory inference.',
 'train_mask_title':'Training: single-choice action-mask rate',
 'mask_y':'Constrained decisions (%)', 'train_seed':'Training seed',
 'train_teleport_title':'Training-stage SUMO teleport warnings',
 'warnings':'Teleport warnings (count)',
 'train_schedule_title':'Recorded training-demand curriculum (not learning performance)',
 'episode':'SUMO training episode index', 'train_demand':'Training route seed',
 'train_curve_title':'Recorded PPO training trajectories',
 'train_steps':'Agent transitions', 'train_update':'Optimizer update',
 'loss_title':'PPO diagnostics recorded during optimizer updates',
 'metric_reward':'Mean episode reward (if genuinely logged)',
 'metric_loss':'PPO loss / diagnostics',
 'resource_title':'Measured computation resources (newly instrumented jobs only)',
 'wall':'Elapsed time (min)', 'memory':'Peak process-tree RAM (MiB)',
 'hardware':'Measured hardware usage, not inferred from checkpoint files',
},
'ru':{
 'gate_title':'Тестовая выборка: допустимость результатов (100 запусков)',
 'gate_sub':'Зелёный: 1312 прибывших, 1200 из когорты, 0 телепортаций  |  Красный: не соответствует',
 'x_seed':'Seed обучения / тестовый сценарий','eligible':'Соответствует','ineligible':'Не соответствует',
 'outcome_title':'Надёжность по всем тестовым запускам',
 'eligible_count':'Допустимые запуски (из 25)', 'teleports':'События телепортации',
 'unfinished':'Незавершённые поездки', 'comp_title':'Доля завершённых поездок когорты',
 'cohort_percent':'Доля прибывших из когорты (%)',
 'lower_title':'Ограниченное время от планового отправления до прибытия',
 'lower_y':'Нижняя граница времени до прибытия (с / автомобиль)',
 'lower_note':'Цензурирование на 4200 с; это НЕ время ожидания. Телепортации учитываются.',
 'waiting_title':'Время ожидания: 19 полностью допустимых парных блоков',
 'waiting_y':'Среднее время ожидания (с / автомобиль)',
 'waiting_note':'Только 19 из 25 блоков; возможна систематическая ошибка отбора.',
 'factor_title':'Парные эффекты факторного плана (19 блоков)',
 'effect_y':'Разность времени ожидания (с / автомобиль)',
 'effect_labels':['Соседние узлы','Штраф pressure','Взаимодействие'],
 'factor_note':'Описательные средние; отрицательный эффект означает меньшее ожидание.',
 'train_mask_title':'Обучение: доля решений с одним допустимым действием',
 'mask_y':'Ограниченные решения (%)', 'train_seed':'Seed обучения',
 'train_teleport_title':'Предупреждения о телепортации во время обучения',
 'warnings':'Предупреждения о телепортации (число)',
 'train_schedule_title':'Порядок обучающих сценариев (не показатель качества обучения)',
 'episode':'Номер эпизода обучения в SUMO', 'train_demand':'Seed обучающего маршрута',
 'train_curve_title':'Записанные кривые обучения PPO',
 'train_steps':'Переходы агентов', 'train_update':'Шаг оптимизации',
 'loss_title':'Диагностика PPO, записанная при обновлении параметров',
 'metric_reward':'Средняя награда за эпизод (если записана)',
 'metric_loss':'Функция потерь / диагностика PPO',
 'resource_title':'Измеренные вычислительные ресурсы (только новые запуски)',
 'wall':'Время выполнения (мин)', 'memory':'Максимальная RAM процесса и дочерних процессов (МиБ)',
 'hardware':'Измеренные ресурсы, а не значения, восстановленные из checkpoint',
}}


def ensure(cond, msg):
    if not cond: raise RuntimeError('AUDIT FAILURE: '+msg)


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for buf in iter(lambda:f.read(1024*1024),b''):h.update(buf)
    return h.hexdigest()


def init_style():
    # DejaVu Sans contains Cyrillic; bundled with Matplotlib. No font redistribution.
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10.2,
                         'axes.titlesize':13, 'axes.titleweight':'semibold',
                         'axes.spines.top':False,'axes.spines.right':False,
                         'axes.grid':False,'figure.facecolor':'white',
                         'axes.facecolor':'white','savefig.facecolor':'white',
                         'svg.fonttype':'path'})


def render(fig, root, lang, name):
    folder=Path(root)/lang.upper()
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder/f'{name}.png',dpi=260,bbox_inches='tight',pad_inches=.18)
    fig.savefig(folder/f'{name}.svg',bbox_inches='tight',pad_inches=.18)
    plt.close(fig)
    return [str(folder/f'{name}.png'), str(folder/f'{name}.svg')]


def boolify(series):
    vals=series.astype(str).str.strip().str.lower()
    ensure(vals.isin(('true','false','1','0')).all(), 'Unrecognized boolean eligibility')
    return vals.isin(('true','1'))


def load_run_rows_from_json(folder):
    p=Path(folder)/'runs'
    js=sorted(p.glob('*.json'))
    if not js:return None
    return pd.DataFrame([json.loads(x.read_text(encoding='utf-8')) for x in js])


def load_runs(root, explicit=None):
    if explicit:
        p=Path(explicit);ensure(p.is_file(),f'Missing --runs-csv {p}')
        return pd.read_csv(p,encoding='utf-8-sig'), str(p)
    candidates=[root/'STEP_5_30_OUTPUT'/'100_test_runs_audited.csv',
                root/'04_Experiments'/'multi_agent_design'/'STEP_5_30_OUTPUT'/'100_test_runs_audited.csv']
    for p in candidates:
        if p.is_file():return pd.read_csv(p,encoding='utf-8-sig'), str(p)
    old=root/'04_Experiments'/'multi_agent_design'/'v2_external_test_v1'
    df=load_run_rows_from_json(old)
    return (df,str(old/'runs')) if df is not None else (None,None)


def validate_runs(df):
    ensure(NECESSARY_COLS.issubset(df.columns),f'Missing columns {NECESSARY_COLS-set(df.columns)}')
    df=df.copy()
    for c in ('training_seed','test_demand_seed','arrived','teleports','cohort_completed'):
        df[c]=pd.to_numeric(df[c],errors='raise').astype(int)
    df['eligible']=boolify(df['waiting_ranking_eligible'])
    ensure(len(df)==100,'Expected exactly 100 frozen test cases')
    keys=df[['variant','training_seed','test_demand_seed']].apply(tuple,axis=1)
    want={(a,s,d) for a in ARMS for s in TRAIN_SEEDS for d in DEMAND_SEEDS}
    ensure(set(keys)==want and len(set(keys))==100,'Missing/duplicate 4x5x5 cell')
    ensure(df['arrived'].between(0,1312).all(),'Arrivals outside [0,1312]')
    ensure(df['cohort_completed'].between(0,1200).all(),'Cohort outside [0,1200]')
    ensure((df['teleports']>=0).all(),'Negative teleport counts')
    if {'departed','remaining'}.issubset(df.columns):
        computed=(df['arrived']==1312)&(df['departed']==1312)&(df['teleports']==0)&(df['cohort_completed']==1200)&(df['remaining']==0)
        ensure((computed==df['eligible']).all(),'Stored eligibility vs independent gate mismatch')
    else:
        ensure((~df['eligible']|((df['arrived']==1312)&(df['teleports']==0)&(df['cohort_completed']==1200))).all(),
               'Eligible row contradicts trip counts')
    numeric_fields=['all_demand_unfinished','cohort_waiting_s_IF_ELIGIBLE',
                    'cohort_restricted_scheduled_to_arrival_LOWER_BOUND_s','arrived_3600']
    for c in numeric_fields:
        if c in df:df[c]=pd.to_numeric(df[c],errors='coerce')
    if 'cohort_waiting_s_IF_ELIGIBLE' in df:
        gated=df['cohort_waiting_s_IF_ELIGIBLE']
        ensure(gated[~df['eligible']].isna().all(),'Invalid-run waiting was not suppressed')
        ensure(gated[df['eligible']].notna().all(),'Eligible run lacks waiting time')
    return df


def get_meta(root):
    folder=root/'04_Experiments'/'multi_agent_design'/'v2_formal_train_v1'
    arr=[]
    for arm in ARMS:
        for s in TRAIN_SEEDS:
            job=f'{arm.lower().replace("-","_")}_v2_seed{s}'
            p=folder/job/'training_metadata.json'
            if not p.is_file():continue
            a=json.loads(p.read_text(encoding='utf-8'))
            ensure(a.get('variant')==arm and int(a.get('training_seed',-1))==s,
                   f'Train metadata variant/seed mismatch {p}')
            audit=a.get('mask_audit',{})
            transitions=int(a['agent_timesteps'])
            ensure(transitions>0 and 0<=int(audit['single_choice'])<=transitions,'Bad training mask counters')
            warning_count=None
            log=folder/'runner_logs'/(job+'.console.log')
            if log.is_file():
                warning_count=sum('Warning: Teleporting vehicle' in line
                                  for line in log.open(encoding='utf-8',errors='replace'))
            arr.append({'variant':arm,'training_seed':s,'transitions':transitions,
                        'n_updates':int(a['optimizer_updates']),
                        'episodes':int(audit['completed_episodes']),
                        'single_choice_rate':int(audit['single_choice'])/transitions,
                        'warnings':warning_count,'route_events':a.get('route_events',[]),
                        'meta_file':str(p)})
    return arr


def load_training_ledger_csv(path):
    """Fallback ONLY when actual training_metadata.json files are unavailable.
    Derived from the user's previously supplied formal training terminal logs;
    not a time series, and not a substitute for original metadata audit.
    """
    t=pd.read_csv(path,encoding='utf-8-sig')
    required={'variant','training_seed','transitions','optimizer_updates',
              'completed_episodes','single_choice_masks','training_teleport_warnings'}
    ensure(required.issubset(t.columns),'Training ledger lacks columns')
    expect={(a,s) for a in ARMS for s in TRAIN_SEEDS}
    ensure({(r.variant,int(r.training_seed)) for r in t.itertuples()}==expect and len(t)==20,
           'Training ledger is not exactly the 20 jobs')
    out=[]
    for r in t.itertuples(index=False):
        steps=int(r.transitions);one=int(r.single_choice_masks)
        ensure(steps==57600 and 0<=one<=steps and int(r.optimizer_updates)==750,
               'Unexpected training budget in user-supplied ledger')
        out.append({'variant':r.variant,'training_seed':int(r.training_seed),
            'transitions':steps,'n_updates':int(r.optimizer_updates),
            'episodes':int(r.completed_episodes),'single_choice_rate':one/steps,
            'warnings':int(r.training_teleport_warnings),'route_events':[],
            'meta_file':str(path),'source_type':'terminal_summary_not_original_json'})
    return out


def load_training_curves(root, trace_root=None):
    """Only real, preexisting CSV traces. SB3 logger CSV or new diagnostic trace.

    Historical formal V2 runner used verbose=0 and did not save progress.csv;
    missing curves are documented, never interpolated from a final checkpoint.
    """
    folder=(Path(trace_root).resolve() if trace_root else
            root/'04_Experiments'/'multi_agent_design'/'v2_formal_train_v1')
    alltr=[]; paths=[]
    for arm in ARMS:
        for s in TRAIN_SEEDS:
            jid=f'{arm.lower().replace("-","_")}_v2_seed{s}'
            dd=folder/jid
            candidates=[dd/'progress.csv',dd/'training_progress.csv',
                        dd/'metrics'/'optimizer_updates.csv',dd/'metrics'/'rollouts.csv',
                        dd/'metrics'/'completed_episode_returns.csv']
            for p in candidates:
                if not p.is_file():continue
                t=pd.read_csv(p)
                if t.empty:continue
                xcol=next((k for k in ('time/total_timesteps','timesteps','agent_timesteps','num_timesteps') if k in t),None)
                if xcol is None:continue
                t=t.copy()
                t['_timestep']=pd.to_numeric(t[xcol],errors='coerce')
                t=t.dropna(subset=['_timestep'])
                t['_variant']=arm;t['_seed']=s;t['_source']=str(p)
                alltr.append(t);paths.append(str(p))
    return alltr,paths


def plot_gate(df, output, lang):
    d=LABELS[lang]; grid=np.zeros((4,25),dtype=int)
    lookup=df.set_index(['variant','training_seed','test_demand_seed'])
    for i,a in enumerate(ARMS):
        for j,(s,k) in enumerate(((s,k) for s in TRAIN_SEEDS for k in DEMAND_SEEDS)):
            grid[i,j]=0 if bool(lookup.loc[(a,s,k),'eligible']) else 1
    fig,ax=plt.subplots(figsize=(13.2,4.5))
    ax.imshow(grid,cmap=ListedColormap(['#d9eee5','#e5b0a3']),vmin=0,vmax=1,aspect='auto')
    for i in range(4):
        for j in range(25):ax.text(j,i,'✓' if grid[i,j]==0 else '×',ha='center',va='center',color='#19382f',fontsize=12)
    ax.set_yticks(range(4),ARMS);ax.set_xticks(range(25),[f'{s}\n{str(k)[-2:]}' for s in TRAIN_SEEDS for k in DEMAND_SEEDS],fontsize=8)
    for j in (4.5,9.5,14.5,19.5):ax.axvline(j,color='white',lw=3)
    ax.set_title(d['gate_title'],pad=16);ax.set_xlabel(d['x_seed']);
    fig.text(.50,.03,d['gate_sub'],ha='center',fontsize=9,color='#45515b')
    fig.tight_layout(rect=[0,.06,1,1]);return render(fig,output,lang,'01_test_eligibility')


def plot_outcomes(df, output, lang):
    d=LABELS[lang]
    counts=[int(df.loc[df.variant==a,'eligible'].sum()) for a in ARMS]
    tele=[int(df.loc[df.variant==a,'teleports'].sum()) for a in ARMS]
    unfinished=[int(df.loc[df.variant==a,'all_demand_unfinished'].sum()) if 'all_demand_unfinished' in df else 1312*25-int(df.loc[df.variant==a,'arrived'].sum()) for a in ARMS]
    fig,axes=plt.subplots(1,3,figsize=(14.5,4.7));x=np.arange(4)
    for ax, vals, title, upper in zip(axes,[counts,tele,unfinished],
                                     [d['eligible_count'],d['teleports'],d['unfinished']],
                                     [25,max(tele)+max(3,max(tele)*.25),max(unfinished)+max(4,max(unfinished)*.25)]):
        bars=ax.bar(x,vals,color=[PALETTE[a] for a in ARMS],width=.67)
        ax.set_xticks(x,ARMS,rotation=23,ha='right');ax.set_title(title)
        ax.set_ylim(0,upper+(.5 if title==d['eligible_count'] else 0));ax.yaxis.grid(True,alpha=.15)
        for b,v in zip(bars,vals):ax.text(b.get_x()+b.get_width()/2,v+.12,str(v),ha='center',fontsize=10)
    fig.suptitle(d['outcome_title'],fontweight='semibold',fontsize=15)
    fig.tight_layout();return render(fig,output,lang,'02_test_reliability')


def plot_completion(df,output,lang):
    d=LABELS[lang]
    vals=[float(df.loc[df.variant==a,'cohort_completed'].sum()/(25*1200)*100) for a in ARMS]
    fig,ax=plt.subplots(figsize=(8.5,5.3));x=np.arange(4)
    b=ax.bar(x,vals,color=[PALETTE[a] for a in ARMS],width=.68)
    ax.set_ylim(0,106);ax.set_ylabel(d['cohort_percent']);ax.set_title(d['comp_title']);ax.set_xticks(x,ARMS)
    for br,v in zip(b,vals):ax.text(br.get_x()+br.get_width()/2,v+1,f'{v:.3f}%',ha='center',fontsize=11)
    ax.yaxis.grid(alpha=.15);fig.tight_layout();return render(fig,output,lang,'03_cohort_completion')


def plot_lower(df,output,lang):
    d=LABELS[lang];field='cohort_restricted_scheduled_to_arrival_LOWER_BOUND_s'
    if field not in df.columns or df[field].isna().any():return []
    fig,ax=plt.subplots(figsize=(10.3,5.2))
    data=[df.loc[df.variant==a,field].to_numpy(dtype=float) for a in ARMS]
    box=ax.boxplot(data,positions=np.arange(1,5),widths=.5,patch_artist=True,showfliers=True)
    for patch,a in zip(box['boxes'],ARMS):patch.set_facecolor(PALETTE[a]);patch.set_alpha(.30)
    for i,(a,vals) in enumerate(zip(ARMS,data),1):
        # deterministic spread, not random jitter
        offs=np.linspace(-.13,.13,len(vals));ax.scatter(i+offs,vals,s=13,alpha=.4,color=PALETTE[a])
        ax.scatter(i,float(np.mean(vals)),marker='D',s=60,edgecolor='white',linewidth=.8,color=PALETTE[a],zorder=5)
    ax.set_xticks(range(1,5),ARMS);ax.set_ylabel(d['lower_y']);ax.set_title(d['lower_title']);ax.yaxis.grid(alpha=.16)
    fig.text(.5,.01,d['lower_note'],fontsize=8.8,ha='center',color='#46535e')
    fig.tight_layout(rect=[0,.045,1,1]);return render(fig,output,lang,'04_test_allrun_censored_lower_bound')


def paired_waiting(df):
    if 'cohort_waiting_s_IF_ELIGIBLE' not in df:return None
    temp=df.set_index(['training_seed','test_demand_seed','variant'])
    g=temp['eligible'].unstack('variant').reindex(columns=ARMS)
    keep=g.all(axis=1)
    x=temp['cohort_waiting_s_IF_ELIGIBLE'].unstack('variant').reindex(columns=ARMS)
    x=x.loc[keep].sort_index()
    ensure(x.notna().all().all(),'Missing waiting for eligible paired blocks')
    return x


def plot_waiting(df,output,lang):
    d=LABELS[lang];paired=paired_waiting(df)
    if paired is None or paired.empty:return []
    fig,ax=plt.subplots(figsize=(10.2,5.6))
    for i,a in enumerate(ARMS):
        vals=paired[a].to_numpy(dtype=float)
        xx=i+np.linspace(-.14,.14,len(vals))
        ax.scatter(xx,vals,s=24,color=PALETTE[a],alpha=.40)
        av=float(vals.mean());ax.hlines(av,i-.27,i+.27,color=PALETTE[a],lw=4)
        ax.text(i+.22,av+0.2,f'{av:.2f}',fontsize=10,color=PALETTE[a])
    ax.set_xticks(range(4),ARMS);ax.set_title(d['waiting_title']);ax.set_ylabel(d['waiting_y'])
    ax.yaxis.grid(alpha=.15);fig.text(.5,.015,d['waiting_note'],fontsize=8.6,ha='center',color='#45515b')
    fig.tight_layout(rect=[0,.045,1,1]);return render(fig,output,lang,'05_waiting_complete_case_19blocks')


def plot_factor(df,output,lang):
    d=LABELS[lang];v=paired_waiting(df)
    if v is None or v.empty:return []
    ne=((v['PPO-QN']-v['PPO-Q'])+(v['PPO-QPN']-v['PPO-QP']))/2
    pr=((v['PPO-QP']-v['PPO-Q'])+(v['PPO-QPN']-v['PPO-QN']))/2
    it=v['PPO-QPN']-v['PPO-QP']-v['PPO-QN']+v['PPO-Q']
    vals=[ne,pr,it]; means=[float(z.mean()) for z in vals]
    fig,ax=plt.subplots(figsize=(9.5,5.7));x=np.arange(3)
    ax.axhline(0,color='#616d78',lw=1)
    for i,z in enumerate(vals):
        ax.scatter(np.full(len(z),i)+np.linspace(-.16,.16,len(z)),z.values,s=22,alpha=.35,color='#475569')
        ax.plot(i,means[i],marker='D',markersize=11,color=['#347ab4','#ce762e','#8c59a6'][i])
        ax.text(i+.12,means[i],f'{means[i]:+.2f}',fontsize=11,va='center')
    ax.set_xticks(x,d['effect_labels']);ax.set_ylabel(d['effect_y']);ax.set_title(d['factor_title']);ax.yaxis.grid(alpha=.15)
    fig.text(.5,.015,d['factor_note'],fontsize=8.8,ha='center',color='#45515b')
    fig.tight_layout(rect=[0,.055,1,1]);return render(fig,output,lang,'06_factorial_descriptive')


def plot_training_masks(meta,output,lang):
    if len(meta)!=20:return []
    d=LABELS[lang];m={(a['variant'],a['training_seed']):a for a in meta}
    fig,ax=plt.subplots(figsize=(12.2,5.2));x=np.arange(5);width=.20
    for j,a in enumerate(ARMS):
        vals=[100*m[(a,s)]['single_choice_rate'] for s in TRAIN_SEEDS]
        ax.bar(x+(j-1.5)*width,vals,width,label=a,color=PALETTE[a])
    ax.set_xticks(x,TRAIN_SEEDS);ax.set_xlabel(d['train_seed']);ax.set_ylabel(d['mask_y']);ax.set_ylim(0,100)
    ax.set_title(d['train_mask_title']);ax.legend(ncol=4,loc='upper center',bbox_to_anchor=(.5,1.02))
    ax.yaxis.grid(alpha=.16);fig.tight_layout();return render(fig,output,lang,'07_training_action_mask')


def plot_training_budget(meta,output,lang):
    if len(meta)!=20:return []
    total={a:sum(z['transitions'] for z in meta if z['variant']==a) for a in ARMS}
    fig,ax=plt.subplots(figsize=(9.4,5.3));x=np.arange(4)
    bars=ax.bar(x,[total[a] for a in ARMS],color=[PALETTE[a] for a in ARMS],width=.62)
    ax.set_xticks(x,ARMS);ax.set_ylabel('Agent transitions' if lang=='en' else 'Переходы агентов')
    ax.set_title('Measured training budget: 20 frozen checkpoints' if lang=='en' else
                 'Объём обучения: 20 зафиксированных checkpoint')
    ax.yaxis.grid(alpha=.14)
    for bar,a in zip(bars,ARMS):
        ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+7000,
                f'{total[a]:,}'.replace(',',' '),ha='center')
    ax.set_ylim(0,max(total.values())*1.15)
    fig.tight_layout();return render(fig,output,lang,'08_training_compute_budget')


def plot_training_warnings(meta,output,lang):
    if len(meta)!=20 or any(z['warnings'] is None for z in meta):return []
    d=LABELS[lang];m={(a['variant'],a['training_seed']):a for a in meta}
    fig,ax=plt.subplots(figsize=(12.3,5.1));x=np.arange(5);width=.20
    for j,a in enumerate(ARMS):
        vals=[m[(a,s)]['warnings'] for s in TRAIN_SEEDS]
        ax.bar(x+(j-1.5)*width,vals,width,label=a,color=PALETTE[a])
    ax.set_xticks(x,TRAIN_SEEDS);ax.set_xlabel(d['train_seed']);ax.set_ylabel(d['warnings']);ax.set_title(d['train_teleport_title']);
    ax.legend(ncol=4);ax.yaxis.grid(alpha=.15);fig.tight_layout();return render(fig,output,lang,'09_training_teleport_warnings')


def plot_curriculum(meta,output,lang):
    if len(meta)!=20 or any(len(z['route_events'])!=27 for z in meta):return []
    d=LABELS[lang];fig,ax=plt.subplots(figsize=(13.2,5.2))
    names=[];mat=[]
    for a in ARMS:
        for s in TRAIN_SEEDS:
            z=next(r for r in meta if r['variant']==a and r['training_seed']==s)
            seq=[int(v['demand_seed']) for v in z['route_events']]
            mat.append([s-51001 for s in seq]);names.append(f'{a} / {s}')
    ax.imshow(mat,aspect='auto',cmap=plt.get_cmap('viridis',6),vmin=-.5,vmax=5.5,interpolation='nearest')
    ax.set_yticks(range(20),names,fontsize=7.8);ax.set_xticks(range(0,27,2),range(0,27,2));ax.set_xlabel(d['episode'])
    ax.set_title(d['train_schedule_title']);fig.tight_layout();return render(fig,output,lang,'10_training_demand_curriculum')


def plot_training_metric(traces, metric, output, lang):
    records=[]
    for t in traces:
        rawcol=next((k for k,val in METRICS.items() if val==metric and k in t),None)
        if rawcol is None and metric not in t:continue
        col=rawcol or metric
        v=t[['_timestep','_variant','_seed',col]].copy()
        v[col]=pd.to_numeric(v[col],errors='coerce')
        v=v.dropna(subset=[col]);v=v.rename(columns={col:'value'})
        records.append(v)
    if not records:return []
    d=LABELS[lang];fig,ax=plt.subplots(figsize=(11.2,5.4))
    data=pd.concat(records,ignore_index=True)
    for a in ARMS:
        one=data[data._variant==a]
        if one.empty:continue
        for _,t in one.groupby('_seed'):
            t=t.sort_values('_timestep').drop_duplicates('_timestep',keep='last')
            ax.plot(t['_timestep'],t.value,color=PALETTE[a],alpha=.14,lw=.75)
        # Aggregate across training seeds only where at least one has a recorded value;
        # no fabricated points or extrapolated curves.
        means=one.groupby('_timestep',sort=True).value.mean()
        if len(means):ax.plot(means.index,means.values,lw=2.2,color=PALETTE[a],label=a)
    ax.set_title(f"{d['train_curve_title']} — {metric.replace('_',' ')}")
    ax.set_xlabel(d['train_steps']);ax.set_ylabel(metric.replace('_',' '));ax.yaxis.grid(alpha=.14);ax.legend(ncol=4)
    fig.tight_layout();return render(fig,output,lang,'11_training_'+metric)


def plot_resources(root,output,lang):
    d=LABELS[lang]
    base=root/'04_Experiments'/'multi_agent_design'
    dirs=(base/'v2_formal_train_v1',base/'resource_diagnostic_v2')
    paths=sorted(p for dd in dirs if dd.exists() for p in dd.rglob('resources.json'))
    rec=[]
    for p in paths:
        a=json.loads(p.read_text(encoding='utf-8'))
        if a.get('wall_seconds') is None or a.get('peak_tree_rss_mib') is None:continue
        rec.append((p.parent.name,float(a['wall_seconds'])/60,float(a['peak_tree_rss_mib'])))
    if not rec:return []
    fig,axs=plt.subplots(1,2,figsize=(13.2,5.0));x=np.arange(len(rec))
    for ax,indx,title in zip(axs,[1,2],[d['wall'],d['memory']]):
        ax.bar(x,[q[indx] for q in rec],color='#4389a8');ax.set_title(title)
        ax.set_xticks(x,[q[0] for q in rec],rotation=80,fontsize=7);ax.yaxis.grid(alpha=.15)
    fig.suptitle(d['resource_title']);fig.text(.5,.015,d['hardware'],ha='center',fontsize=8.8)
    fig.tight_layout(rect=[0,.05,1,.96]);return render(fig,output,lang,'12_measured_compute_resources')


def plot_training_workflow(output,lang):
    """Architectural flowchart from the *known* frozen PPO configuration, not a learning curve."""
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    if lang=='en':
        title='Parameter-sharing MaskablePPO: frozen V2 training workflow'
        labels=[
            ('Six TRAIN demand routes', '51001–51006; rotating schedule'),
            ('SUMO traffic environment', 'A2 / A3 / A4; two physical junctions'),
            ('Observation and action mask', '36 features / agent; keep or switch'),
            ('One shared MaskablePPO policy', '13,251 parameters; action each 5 s'),
            ('Simulate and collect rewards', 'Queue, optionally + 0.10 pressure penalty'),
            ('Rollout and policy update', '256 ticks × 3 agents = 768 transitions'),
            ('Repeat and save checkpoint', '75 rollouts, 750 optimizer epochs; 57,600 transitions')]
        footer='Schematic of implemented procedure; NOT an empirical learning/convergence curve.'
    else:
        title='Совместная MaskablePPO: схема обучения V2'
        labels=[
            ('Шесть обучающих маршрутов', '51001–51006; циклический порядок'),
            ('Транспортная среда SUMO', 'A2 / A3 / A4; два физических перекрёстка'),
            ('Наблюдение и маска действий', '36 признаков на агента; удержать / сменить фазу'),
            ('Единая политика MaskablePPO', '13 251 параметр; действие каждые 5 с'),
            ('Шаг симуляции и награда', 'Очередь; опционально штраф pressure × 0,10'),
            ('Rollout и обновление PPO', '256 шагов × 3 агента = 768 переходов'),
            ('Повторение и сохранение модели', '75 rollout, 750 эпох оптимизации; 57 600 переходов')]
        footer='Схема реализованного алгоритма; НЕ график обучения или сходимости.'
    fig,ax=plt.subplots(figsize=(13.5,10.2));ax.set_xlim(0,10);ax.set_ylim(0,10);ax.axis('off')
    ys=[8.9,7.62,6.34,5.06,3.78,2.5,1.22]
    fills=['#edf3f9','#e8f2f9','#e7f4f1','#eaeaf7','#fdf0df','#eff0f3','#e2eee9']
    for i,((line1,line2),y,fill) in enumerate(zip(labels,ys,fills)):
        ax.add_patch(FancyBboxPatch((1.2,y-.41),7.6,.82,boxstyle='round,pad=0.15,rounding_size=.13',
                    facecolor=fill,edgecolor='#62778b',linewidth=1.2))
        ax.text(5,y+.15,line1,ha='center',va='center',fontsize=12.2,fontweight='bold',color='#233447')
        ax.text(5,y-.17,line2,ha='center',va='center',fontsize=10.7,color='#465d72')
        if i<len(labels)-1:
            ax.add_patch(FancyArrowPatch((5,y-.52),(5,ys[i+1]+.51),arrowstyle='-|>',
                            mutation_scale=14,linewidth=1.7,color='#536b7f'))
    ax.text(5,9.7,title,ha='center',va='center',fontsize=15,fontweight='bold')
    ax.text(5,.25,footer,ha='center',va='center',fontsize=9.7,color='#536271')
    fig.tight_layout();return render(fig,output,lang,'00_ppo_training_workflow')


def compile_report(root, source,df,meta,traces,paths,generated,out):
    report={
        'created_utc':datetime.now(timezone.utc).isoformat(),
        'mode':'READ_ONLY_GRAPH_CREATION_NO_RETRAIN_NO_SELECTION',
        'project_root':str(root),
        'test_source':source, 'test_source_sha256':sha256(source) if source and Path(source).is_file() else None,
        'n_test_runs':len(df) if df is not None else 0,
        'eligible_runs':int(df.eligible.sum()) if df is not None else None,
        'four_arm_complete_blocks':len(paired_waiting(df)) if df is not None and 'cohort_waiting_s_IF_ELIGIBLE' in df else None,
        'n_training_records':len(meta),
        'training_records_source':meta[0].get('source_type','original_training_metadata_json') if meta else None,
        'n_training_curves_csv':len(paths),
        'training_trace_sources':paths,
        'training_trace_warning':'IF provided from a separate --trace-root: UNFROZEN DIAGNOSTIC, not historical formal V2',
        'training_loss_recoverable':bool(any(('train/value_loss' in t or 'value_loss' in t) for t in traces)),
        'real_training_elapsed_seconds_available':bool([p for dd in (root/'04_Experiments'/'multi_agent_design'/'v2_formal_train_v1',root/'04_Experiments'/'multi_agent_design'/'resource_diagnostic_v2') if dd.exists() for p in dd.rglob('resources.json')]),
        'accuracy_status':'NOT_APPLICABLE: MaskablePPO controls discrete signals; no supervised ground-truth action class.',
        'missing_metrics_cannot_reconstruct':['policy/value loss and KL without raw progress traces',
            'historical wall clock/CPU/GPU/memory without contemporaneous resource logs',
            'true training reward convergence curve without per-step/episode reward logging'],
        'generated_plots':generated,
        'note':'Do not interpret complete-case waiting as a ranking on all 25 test blocks. No new evaluation.'
    }
    with (out/'data_availability_and_provenance.json').open('x',encoding='utf-8') as f:
        json.dump(report,f,ensure_ascii=False,indent=2)
    return report


def selftest():
    # Strict synthetic structure validates gates and absence of fabricated training curves.
    rec=[]
    for a in ARMS:
        for s in TRAIN_SEEDS:
            for demand in DEMAND_SEEDS:
                fail=(a=='PPO-QPN' and s==44 and demand==73005)
                rec.append({'variant':a,'training_seed':s,'test_demand_seed':demand,
                 'arrived':1312,'departed':1312,'remaining':0,'teleports':1 if fail else 0,
                 'cohort_completed':1200,'waiting_ranking_eligible':not fail,
                 'cohort_waiting_s_IF_ELIGIBLE':float('nan') if fail else 20.0,
                 'cohort_restricted_scheduled_to_arrival_LOWER_BOUND_s':175.0})
    d=validate_runs(pd.DataFrame(rec))
    assert len(paired_waiting(d))==24 and len(d)==100 and int(d.eligible.sum())==99
    assert not load_training_curves(Path('/not/a/project'))[0]
    bad=d.copy();bad.loc[bad.index[0],'eligible']=False  # validate raw gate, not derived column
    bad.loc[bad.index[0],'waiting_ranking_eligible']=False
    try:validate_runs(bad);raise AssertionError('Mismatch not detected')
    except RuntimeError:pass
    assert not any(v=='accuracy' for v in METRICS.values())
    print('PASS: 4×5×5 expected cells; strict eligibility/complete-case and mismatch rejection')
    print('PASS: missing training loss/reward history is not fabricated; accuracy not applicable')
    print('PASS: self-test creates NO outputs, opens NO SUMO routes or checkpoints')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    p=ap.add_mutually_exclusive_group(required=True)
    p.add_argument('--self-test',action='store_true')
    p.add_argument('--audit',action='store_true')
    p.add_argument('--run',action='store_true')
    ap.add_argument('--project-root',type=Path,default=Path(__file__).resolve().parents[1])
    ap.add_argument('--runs-csv',type=Path,help='Optional STEP 5.30 CSV; else read original 100 test JSONs in project')
    ap.add_argument('--train-summary-csv',type=Path,help='Fallback 20-row terminal-summary CSV if original train metadata is missing')
    ap.add_argument('--trace-root',type=Path,help='Separate UNFROZEN diagnostic job folder with per-job metrics CSV')
    ap.add_argument('--out',type=Path,help='Output location (defaults under project reports; never overwrite)')
    a=ap.parse_args()
    if a.self_test:selftest();return
    root=a.project_root.expanduser().resolve()
    df,source=load_runs(root,a.runs_csv)
    if df is not None:df=validate_runs(df)
    meta=get_meta(root)
    if a.train_summary_csv is not None and len(meta)==0:
        meta=load_training_ledger_csv(a.train_summary_csv)
    traces,tracepaths=load_training_curves(root,a.trace_root)
    print('PROJECT:',root)
    print('TEST RUNS:',len(df) if df is not None else 'NOT FOUND')
    if df is not None:
        print('ELIGIBLE:',int(df.eligible.sum()),'/',len(df),'FOUR-ARM PAIRS:',len(paired_waiting(df)))
    print('TRAINING RECORDS:',len(meta),'/20; PPO TRACE CSV:',len(tracepaths))
    print('NOTE: supervised accuracy is not a valid PPO metric')
    if not tracepaths:
        print('WARNING: historical PPO reward/loss/KL/entropy series were NOT recorded; no fake learning curves')
    if a.audit:
        print('AUDIT COMPLETED: read only; no plots written');return
    if df is None and not meta and not traces:
        raise RuntimeError('No usable inputs: supply --runs-csv or use an existing full project directory')
    out=a.out.resolve() if a.out else root/'05_Research_Figures'/'ppo_v2_bilingual_en_ru'
    if out.exists() and any(out.iterdir()):
        raise RuntimeError('Refusing to overwrite nonempty output folder: '+str(out))
    out.mkdir(parents=True,exist_ok=True)
    init_style()
    generated=[]
    for lang in ('en','ru'):
        generated+=plot_training_workflow(out,lang)
        if df is not None:
            for f in (plot_gate,plot_outcomes,plot_completion,plot_lower,plot_waiting,plot_factor):
                generated+=f(df,out,lang)
        for f in (plot_training_masks,plot_training_budget,plot_training_warnings,plot_curriculum):
            generated+=f(meta,out,lang)
        for metric in ('episode_reward_mean','policy_gradient_loss','value_loss','entropy_loss','approx_kl','clip_fraction','explained_variance','fps','rollout_mean_reward','episode_team_return'):
            generated+=plot_training_metric(traces,metric,out,lang)
        generated+=plot_resources(root,out,lang)
    report=compile_report(root,source,df,meta,traces,tracepaths,generated,out)
    print('FIGURES:',len(generated)//2,'in both languages; distinct figure types:',len(generated)//4)
    print('SAVED:',out)
    print('AVAILABILITY:',out/'data_availability_and_provenance.json')

if __name__=='__main__':main()
