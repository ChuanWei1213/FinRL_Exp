"""TimeDiff lambda=.5: environment integration, paired PPO pilot, D calibration.

Only 2005-2017 training and 2018 validation episodes are exposed to policies.
No real event backtest, 2019 evaluation or formal multi-seed experiment is run.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd
import torch
from torch import nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.vec_env import DummyVecEnv

from finrl.experiments.timediff_calibration import calibrate_pilot, read_scores
from finrl.experiments.timediff_common import (
    BATCH, N_ENVS, N_STEPS, digest, now, parameter_hash, save_plan, se, serial, sha, shared_sources, write_json,
)
from finrl.experiments.timediff_ppo import run_worker
from finrl.experiments.timediff_paths import TIMEDIFF_ROOT

ROOT=Path(__file__).resolve().parents[2]
SOURCE=TIMEDIFF_ROOT / 'outputs/dow10/conditional/scenario_pilot/loss_ablation_20261115/lambda_0p5/generation'
TICKERS=['AAPL','AMGN','CRM','CSCO','IBM','INTC','MSFT','NKE','VZ','WMT']
EVENTS=['crash_2020','rebound_2020','bear_2022']
CASES=[f'{e}_{error}_f0' for e in EVENTS for error in ('E0','E1')]
FEE=.0025


def action_weights(action):
    logits=5*np.clip(np.asarray(action,dtype=np.float64),-1,1)
    exp=np.exp(logits-logits.max(axis=-1,keepdims=True))
    return exp/exp.sum(axis=-1,keepdims=True)


def transact(previous,target,gross,fee=FEE):
    """Self-financing fee: mu = 1-c*sum(abs(mu*w_stock-old_stock))."""
    previous,target,gross=map(lambda x:np.asarray(x,dtype=np.float64),(previous,target,gross))
    if not (np.isfinite(target).all() and (target>=0).all() and np.allclose(target.sum(axis=-1),1)):
        raise ValueError('Target must be finite long-only unit-sum weights')
    mu=np.ones(target.shape[:-1])
    for _ in range(30):
        updated=1-fee*np.abs(mu[...,None]*target[...,1:]-previous[...,1:]).sum(axis=-1)
        if np.max(np.abs(updated-mu))<1e-13:
            mu=updated;break
        mu=updated
    else:raise RuntimeError('Transaction cost did not converge')
    turnover=np.abs(mu[...,None]*target[...,1:]-previous[...,1:]).sum(axis=-1)
    weighted=target*gross
    growth=weighted.sum(axis=-1)
    factor=mu*growth
    final_weights=weighted/growth[...,None]
    if not ((factor>0).all() and np.isfinite(factor).all()):raise ValueError('Invalid portfolio wealth')
    return factor,final_weights,1-mu,turnover


def observations(prices,day,weights):
    """Causal HLC window, normalized only by its last known close."""
    cube=np.asarray(prices[:,day:day+50],dtype=np.float64).transpose(0,3,2,1)
    denominator=prices[:,day+49,:,0][:,None,:,None]
    return {'state':(cube/denominator).astype(np.float32),'last_action':np.asarray(weights,dtype=np.float32)}


def price_roundoff(values):
    """Snap only source floating-point HLC discrepancies below 1e-9 relative."""
    assert np.isfinite(values).all() and (values>0).all()
    close=values[...,0]
    bad_high=values[...,1]<close;bad_low=values[...,2]>close
    assert (values[...,1]>=close*(1-1e-9)).all()
    assert (values[...,2]<=close*(1+1e-9)).all()
    counts={'high_roundoff_snaps':int(bad_high.sum()),'low_roundoff_snaps':int(bad_low.sum()),'relative_tolerance':1e-9}
    values[...,1]=np.maximum(values[...,1],close)
    values[...,2]=np.minimum(values[...,2],close)
    return counts


def prepare(out,source=SOURCE):
    banks=out/'banks'
    if (banks/'manifest.json').exists():return json.loads((banks/'manifest.json').read_text())
    banks.mkdir(parents=True,exist_ok=True)
    m=json.loads((source/'manifest.json').read_text())
    assert m['generator_metadata']['args']['lambda_condition']==.5
    assert sha(m['checkpoint'])==m['checkpoint_sha256']
    assert sha(m['data'])==m['data_sha256']
    frame=pd.read_csv(m['data'],parse_dates=['date'])
    # Later real prices are excluded before any bank is built.
    frame=frame[frame.date<='2018-12-31']
    wide={k:frame.pivot(index='date',columns='tic',values=k)[TICKERS] for k in ('close','high','low')}
    dates=wide['close'].index
    prices=np.stack([wide[k].to_numpy() for k in ('close','high','low')],axis=-1)
    result={'source':str(source),'source_manifest_sha256':sha(source/'manifest.json'),'checkpoint_sha256':m['checkpoint_sha256'],
            'data_sha256':m['data_sha256'],'observation_keys':['state','last_action'],'obs_days':50,'episode_days':21,'k_max':0,
            'commission':FEE,'reward':'100*log(net_wealth_t/net_wealth_previous)','initial_weights':'all cash; first purchase charged',
            'normalization':'each observed HLC window divided by that asset last known close; no fitted RL scaler',
            'source_note':'only train/validation paths read; no 2019 paths or real event evaluation','banks':{}}
    for split,start,end,stride in [('train','2005-01-01','2017-12-31',1),('validation','2018-01-01','2018-12-31',21)]:
        eligible=np.flatnonzero((dates>=pd.Timestamp(start))&(dates<=pd.Timestamp(end)))
        starts=np.arange(eligible[0]+50,eligible[-1]-20+1,stride)
        values=np.stack([prices[s-50:s+21] for s in starts])
        rounding=price_roundoff(values)
        name=f'real_{split}'
        np.save(banks/f'{name}.npy',values)
        result['banks'][name]={'n':len(values),'sha256':sha(banks/f'{name}.npy'),'history_start':str(dates[starts[0]-50].date()),
                               'first_target':str(dates[starts[0]].date()),'last_target':str(dates[starts[-1]+20].date()),'target_stride':stride,**rounding}
    for fid in CASES+['H_historical']:
        for split in ('train','validation'):
            path=source/fid/split/'paths.npz'
            summary=json.loads((source/fid/split/'summary.json').read_text())
            assert summary['status']=='complete' and sha(path)==summary['artifacts_sha256']['paths.npz']
            with np.load(path,allow_pickle=False) as z:
                assert z['tickers'].tolist()==TICKERS
                index=z['history_index']
                history=np.stack([z[f'history_{k}'][index,-50:] for k in ('close','high','low')],axis=-1)
                future=np.stack([z[k] for k in ('close','high','low')],axis=-1)
                np.testing.assert_allclose(history[:,-1,:,0],z['anchor_close'],rtol=0,atol=0)
                values=np.concatenate([history,future],axis=1)
                rounding=price_roundoff(values)
            name=f'{fid}_{split}'
            np.save(banks/f'{name}.npy',values)
            result['banks'][name]={'n':len(values),'sha256':sha(banks/f'{name}.npy'),'source_paths_sha256':sha(path),
                                   'source':str(path),'labels_in_observation':False,**rounding}
    write_json(banks/'manifest.json',result)
    write_json(out/'step1_data_adapter.json',{'status':'passed','real_validation_episodes':result['banks']['real_validation']['n'],
               'synthetic_training_per_condition':800,'synthetic_validation_per_condition':200,'all_paths_have_50_history_and_21_future':True,
               'generated_target_oracle_labels_excluded_from_observation':True,'manifest':str(banks/'manifest.json')})
    return result


class Controller:
    def __init__(self,real,synthetic,mode,case_id=0,pool_size=16):
        self.real,self.synthetic,self.mode=real,synthetic,mode
        self.pool_size=pool_size
        self.case_id=case_id
        self.rng=np.random.default_rng(np.random.SeedSequence([0,100,case_id]))
        self.samplers=[np.random.default_rng(np.random.SeedSequence([0,200,case_id,i])) for i in range(16)]
        self.generation=0
        self.members=[]
        self.rotate()

    def rotate(self):
        if self.mode=='D':
            half=self.pool_size//2
            self.members=[(0,int(i)) for i in self.rng.choice(len(self.real),half,replace=False)]
            self.members += [(1,int(i)) for i in self.rng.choice(len(self.synthetic),half,replace=False)]
        self.generation+=1

    def pick(self,slot):
        source=0 if self.mode=='R' or slot<8 else 1
        if self.mode=='D':
            # Eight active environments per source; larger pools broaden the
            # retained paths without changing PPO batch size or parallelism.
            half=self.pool_size//2
            members=self.members[:half] if source==0 else self.members[half:]
            assigned=members[slot%8::8]
            source,index=assigned[int(self.samplers[slot].integers(len(assigned)))]
        else:
            bank=self.real if source==0 else self.synthetic
            index=int(self.samplers[slot].integers(len(bank)))
        return source,index

    def prices(self,source,index):return (self.real if source==0 else self.synthetic)[index]

    def replay(self,envs):
        members=self.members if self.mode=='D' else [(e.source,e.index) for e in envs]
        return np.stack([self.prices(source,index) for source,index in members])

    def state(self):
        return {'rng':self.rng.bit_generator.state,'samplers':[s.bit_generator.state for s in self.samplers],
                'members':self.members,'generation':self.generation}

    def restore(self,state):
        self.rng.bit_generator.state=state['rng']
        for rng,value in zip(self.samplers,state['samplers']):rng.bit_generator.state=value
        self.members=[tuple(v) for v in state['members']];self.generation=state['generation']


class PilotEnv(gym.Env):
    metadata={}

    def __init__(self,controller,slot=0):
        self.controller,self.slot=controller,slot
        self.observation_space=spaces.Dict({'state':spaces.Box(0,np.inf,(3,10,50),np.float32),
                                            'last_action':spaces.Box(0,1,(11,),np.float32)})
        self.action_space=spaces.Box(-1,1,(11,),np.float32)
        self.source,self.index=0,0
        self.day=0;self.wealth=1.;self.weights=np.r_[1.,np.zeros(10)]
        self.completed=np.zeros(2,dtype=int)

    def _obs(self):
        obs=observations(self.controller.prices(self.source,self.index)[None],self.day,self.weights[None])
        return {key:value[0] for key,value in obs.items()}

    def reset(self,seed=None,options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.controller.samplers[self.slot]=np.random.default_rng(np.random.SeedSequence([seed,200,self.controller.case_id,self.slot]))
        self.source,self.index=self.controller.pick(self.slot)
        self.day,self.wealth=0,1.
        self.weights=np.r_[1.,np.zeros(10)]
        return self._obs(),{}

    def step_weights(self,target):
        if self.day>=21:raise RuntimeError('Episode already complete; no dummy terminal reward')
        prices=self.controller.prices(self.source,self.index)
        gross=np.r_[1.,prices[self.day+50,:,0]/prices[self.day+49,:,0]]
        factor,weights,cost,turnover=transact(self.weights,target,gross)
        previous=self.wealth
        exposure_delta=float(np.sum(target[1:])-np.sum(self.weights[1:]))
        self.wealth*=float(factor);self.weights=weights;self.day+=1
        reward=100*math.log(float(factor))
        done=self.day==21
        info={'wealth':self.wealth,'previous_wealth':previous,'cost_fraction':float(cost),'turnover':float(turnover),
              'exposure_change_from_trade':exposure_delta,'source':self.source,'path_id':self.index}
        if done:
            self.completed[self.source]+=1
            info['episode']={'r':100*math.log(self.wealth),'l':21}
        return self._obs(),reward,done,False,info

    def step(self,action):return self.step_weights(action_weights(action))

    def state(self):return {'source':self.source,'index':self.index,'day':self.day,'wealth':self.wealth,'weights':self.weights,'completed':self.completed}

    def restore(self,s):
        for key in ('source','index','day','wealth'):setattr(self,key,s[key])
        self.weights=np.array(s['weights']);self.completed=np.array(s['completed'])


class EIIEWindowExtractor(BaseFeaturesExtractor):
    def __init__(self,observation_space):
        super().__init__(observation_space,features_dim=211)
        self.conv=nn.Sequential(nn.Conv2d(3,2,(1,3)),nn.ReLU(),nn.Conv2d(2,20,(1,48)),nn.ReLU(),nn.Flatten())

    def forward(self,observations):return torch.cat([self.conv(observations['state']),observations['last_action']],dim=1)


def evaluate(model,prices):
    prices=np.asarray(prices)
    wealth=np.ones(len(prices));weights=np.zeros((len(prices),11));weights[:,0]=1
    with torch.inference_mode():
        for day in range(21):
            action,_=model.predict(observations(prices,day,weights),deterministic=True)
            target=action_weights(action)
            gross=np.column_stack([np.ones(len(prices)),prices[:,day+50,:,0]/prices[:,day+49,:,0]])
            factor,weights,_cost,_turnover=transact(weights,target,gross)
            wealth*=factor
    return 100*np.log(wealth)


def worker(job_path, stop_after=None):
    return run_worker(
        job_path, stop_after, controller_cls=Controller, env_cls=PilotEnv,
        vec_cls=DummyVecEnv, extractor_cls=EIIEWindowExtractor, evaluate=evaluate,
    )


def make_job(out,name,case,group,updates,repeat=1,pool=16,adaptive=None):
    folder=out/'jobs'/name;folder.mkdir(parents=True,exist_ok=True)
    config={'name':name,'case':case,'case_id':EVENTS.index(case.rsplit('_',2)[0]) if case in CASES else EVENTS.index(case),
            'group':group,'updates':updates,'repeat':repeat,'pool_size':pool,'banks':str(out/'banks'),'threads':2,
            'seed':0,'k_max':0,'commission':FEE,'source_code_sha256':sha(__file__), 'shared_sources':shared_sources()}
    if adaptive is not None:config['adaptive']=adaptive
    target=folder/'job.json'
    if target.exists():assert json.loads(target.read_text())==config
    else:write_json(target,config)
    return target


def run_jobs(out,jobs,workers,stage):
    write_json(out/'status.json',{'status':'running','stage':stage,'jobs':[str(j.parent) for j in jobs],'updated_utc':now()})
    def one(path):
        state=path.parent/'status.json'
        if state.exists() and json.loads(state.read_text())['status']=='complete':return str(path.parent),'cached'
        env=os.environ.copy();env.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
        with (path.parent/'training.log').open('a') as log:
            result=subprocess.run([sys.executable,'-u','-m','finrl.experiments.timediff_scenario_pilot','worker','--job',str(path)],
                                  cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        if result.returncode:raise RuntimeError(f'Job failed: {path.parent}; see training.log')
        return str(path.parent),'complete'
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures={executor.submit(one,j):j for j in jobs}
        for future in as_completed(futures):
            path,state=future.result();print(stage,state,path,flush=True)


def calibration(out, workers):
    return calibrate_pilot(out, CASES, make_job, run_jobs, workers, metadata={
        "threshold_units": "sum of 100*log(net wealth ratios) over a 21-day episode",
        "limitation": "single development seed, few non-overlapping real-2018 episodes; no event performance or 2019 evaluation",
    })


def summarize(out,settings):
    rows=[];initials=set()
    for path in sorted((out/'jobs').glob('*/status.json')):
        s=json.loads(path.read_text());assert s['status']=='complete'
        c=s['config'];initials.add(s['initialization']['policy_sha256'])
        logs=pd.read_csv(path.parent/'updates.csv')
        rows.append({'name':c['name'],'group':c['group'],'steps':s['steps'],'best_2018_real_validation':s['best_validation_score'],
                     'last_2018_real_validation':s['last_validation_score'],'training_seconds':logs.training_seconds.sum(),
                     'validation_seconds':logs.validation_seconds.sum(),'real_episodes':int(logs.completed_real_episodes.iloc[-1]),
                     'synthetic_episodes':int(logs.completed_synthetic_episodes.iloc[-1])})
    assert len(initials)==1,'Paired models must start from identical parameters'
    pd.DataFrame(rows).to_csv(out/'job_summary.csv',index=False)
    matrix=[]
    for case in CASES:
        event=case.rsplit('_',2)[0]
        for group in ('R','H','C','D'):
            name=f'{event}_{group}' if group in ('R','H') else f'{case}_{group}' if group=='C' else f'{case}_D_adaptive'
            matrix.append({'case':case,'group':group,'checkpoint':str(out/'jobs'/name/'best_model.zip'),
                           'last_checkpoint':str(out/'jobs'/name/'latest_model.zip')})
    pd.DataFrame(matrix).to_csv(out/'paired_group_checkpoints.csv',index=False)
    report=['# TimeDiff λ=0.5：步驟 1–3 前測及 D 校準','',
            '本輪僅使用 2005–2017 訓練與 2018 驗證；未讀取 2019 合成測試路徑、未執行 2020／2022 真實事件回測。',
            'seed=0 僅作開發前測。本輪使用 CPU、PPO EIIE 特徵、16 個平行環境；每環境 rollout=504、每更新 8,064 次互動。',
            'R／H／C／最後選定的 D 各跑 32 更新=258,048 次互動；D 固定重複候選各跑 8 更新=64,512 次互動。此為完整 21 日 episode 對齊，原暫定正式步數仍待下一階段確認。','',
            '## 步驟 1：資料及環境','',
            '觀測僅含 50 日 HLC 與前次實際配置；每條訓練 episode 21 步，不添加額外終止 reward。初始全現金，首次買入照常計費。',
            '費用以自融資方程 mu=1-c*sum(abs(mu*target_stock-previous_stock)) 求解；reward=100*log(扣費後資產比)。股票及現金配置非負且合計為一。',
            'RL 使用當前觀測窗最後可知 close 作相對價格標準化；不額外擬合使用未來資料的 scaler。無預測目標、事件標籤或來源旗標進入 observation。','',
            '## 步驟 2：R／H／C／D','',
            '同一 seed 的初始策略參數雜湊全部一致。每個事件獨立訓練；R/H 在同事件 E0/E1 的訓練資料及初次時程相同，引用同事件的相同 checkpoint，不跨事件移轉。',
            'H/C/D 使用八個真實與八個合成活躍環境，每個 episode 等長，因此已完成的 episode 與互動比例均精確為 50%。C/D 使用相同合成路徑池與總互動數。','',
            '## 步驟 3：D 參數及選擇依據','',
            '先在 16 條環境路徑池比較固定重複 1/2/4/8 個完整更新週期。每次 PPO 更新都重新收集 rollout，不重用舊 rollout。',
            '校準主指標是相對同步 C 策略，在固定、不重疊的真實 2018 驗證 episode 上更新 5–8 的平均配對改善。合成 2018 驗證、重播池改善與未改善紀錄另外保存。',
            '若重播改善大於其標準誤、但真實驗證退步大於其標準誤，對較佳重複週期再比較 32/64 條路徑池；活躍環境仍為 16，保持 PPO 更新批次固定。',
            '池大小與最短更新數採配對一個標準誤規則偏向較小值；改善及退步門檻取驗證更新配對標準誤的中位數及第 90 百分位。','',
            '```json',json.dumps(serial(settings),indent=2,ensure_ascii=False),'```','',
            '這些是本輪開發校準數值；正式設定尚需依原計畫步驟 4 的耗時、收斂與正式種子規劃鎖定。沒有強制把 D 結果解讀為優於 C。',
            'adaptive D 遇到平台（連續兩次未超過改善門檻）、驗證退化或最長次數即切換路徑池，且僅在完整 episode／PPO 更新邊界切換。原因及所有未改善更新均記錄於 updates.csv。','',
            '## 交付','',f'- [D 候選比較]({out/"D_calibration_candidates.csv"})。',f'- [選定參數]({out/"D_selected_parameters.json"})。',
            f'- [所有工作摘要]({out/"job_summary.csv"})。',f'- [24 組配對 checkpoint 索引]({out/"paired_group_checkpoints.csv"})。',
            f'- [資料接入稽核]({out/"step1_data_adapter.json"})。',
            '每個工作保存 initial/best/latest checkpoint、optimizer、每次更新的驗證向量、pool 排程、RNG 與環境續跑狀態。','']
    (out/'REPORT.md').write_text('\n'.join(report))
    write_json(out/'status.json',{'status':'complete','scope':'steps1-3 only; seed=0; no real event scoring','jobs':len(rows),
               'identical_initial_policy_sha256':next(iter(initials)),'completed_utc':now(),'report':str(out/'REPORT.md')})


def run(out,workers=2,resume=False):
    out=Path(out).resolve()
    if out.exists() and any(out.iterdir()) and not resume:raise FileExistsError(out)
    out.mkdir(parents=True,exist_ok=True)
    plan = {'created_utc':now(),'scope':'steps1-3 only','source':str(SOURCE),'seed':0,
                  'initial_updates':32,'calibration_updates':8,'n_envs':16,'n_steps':504,'batch_size':504,'n_epochs':10,
                  'workers':workers,'device':'cpu','repeats':[1,2,4,8],'pool_sizes_if_overfit':[16,32,64],
                  'validation_only':'real and synthetic 2018; no 2019 or event scores','code_sha256':sha(__file__), 'shared_sources':shared_sources()}
    save_plan(out, plan, __file__)
    try:
        write_json(out/'status.json',{'status':'running','stage':'step1_data_adapter','updated_utc':now()})
        prepare(out)
        initial=[]
        for event in EVENTS:
            for group in ('R','H'):initial.append(make_job(out,f'{event}_{group}',event,group,32))
        for case in CASES:initial.append(make_job(out,f'{case}_C',case,'C',32))
        run_jobs(out,initial,workers,'step2_R_H_C_training')
        settings=calibration(out,workers)
        summarize(out,settings)
    except Exception as exc:
        write_json(out/'status.json',{'status':'failed','error':f'{type(exc).__name__}: {exc}','updated_utc':now(),
                   'resume_command':f'{sys.executable} -m finrl.experiments.timediff_scenario_pilot run --out {out} --workers {workers} --resume'})
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='cmd',required=True)
    main=sub.add_parser('run');main.add_argument('--out',type=Path,required=True);main.add_argument('--workers',type=int,default=2);main.add_argument('--resume',action='store_true')
    w=sub.add_parser('worker');w.add_argument('--job',type=Path,required=True);w.add_argument('--stop-after-update',type=int)
    prep=sub.add_parser('prepare');prep.add_argument('--out',type=Path,required=True)
    a=parser.parse_args()
    if a.cmd=='worker':worker(a.job,a.stop_after_update)
    elif a.cmd=='prepare':prepare(a.out)
    else:run(a.out,a.workers,a.resume)
