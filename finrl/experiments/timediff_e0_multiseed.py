"""Three E0 conditions, frozen TimeDiff lambda=.5 data, PPO seeds1..10.

Train pool remains2005-2017. Validation targets2018-2019; past-only history
can precede2018. Seed0 calibrates D before all main runs. No event selection.
"""
from __future__ import annotations
import argparse
from functools import partial
from concurrent.futures import ThreadPoolExecutor,as_completed
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from copy import deepcopy
import numpy as np
import pandas as pd
from stable_baselines3.common.vec_env import DummyVecEnv
from finrl.experiments.timediff_calibration import calibrate_grid, read_scores
from finrl.experiments.timediff_common import (
    BATCH, N_ENVS, N_STEPS, digest, now, parameter_hash, save_plan, se, sha, shared_sources, write_json,
)
from finrl.experiments.timediff_ppo import run_worker
from finrl.experiments.timediff_paths import EXPERIMENT_ROOT
from finrl.experiments import timediff_random_k as k

ROOT,SOURCE=k.ROOT,k.SOURCE
PREVIOUS=EXPERIMENT_ROOT / 'random_k_20261116'
DEFAULT_OUT=EXPERIMENT_ROOT / 'e0_10seeds_val2018_2019_20261116'
EVENTS=k.EVENTS
CASES=[f'{event}_E0_f0' for event in EVENTS]
SEEDS=list(range(1,11))
FEE = k.FEE
EIIEWindowExtractor = k.EIIEWindowExtractor
evaluate,validation_row=k.evaluate,k.validation_row
PilotEnv=k.PilotEnv


class Controller(k.Controller):
    """Seed every independent stream, including D pool selection."""
    def __init__(self,real,synthetic,mode,case_id=0,pool_size=16,k_max=21,seed=0):
        super().__init__(real,synthetic,mode,case_id,pool_size,k_max,seed)
        self.rng=np.random.default_rng(np.random.SeedSequence([seed,100,case_id]))
        self.samplers=[np.random.default_rng(np.random.SeedSequence([seed,200,case_id,i])) for i in range(16)]
        self.generation=0;self.members=[];self.rotate()


def build_banks(out):
    out=Path(out);banks=out/'banks';banks.mkdir(parents=True,exist_ok=True)
    path=banks/'manifest.json'
    if path.exists():return json.loads(path.read_text())
    old=json.loads((PREVIOUS/'banks/manifest.json').read_text())
    source=json.loads((SOURCE/'manifest.json').read_text())
    assert source['generator_metadata']['args']['lambda_condition']==.5
    assert sha(source['data'])==source['data_sha256']
    assert sha(source['checkpoint'])==source['checkpoint_sha256']
    result={'created_utc':now(),'generator_lambda':.5,'generator_checkpoint_sha256':source['checkpoint_sha256'],
        'price_source':source['data'],'price_source_sha256':source['data_sha256'],
        'cases':CASES,'train':'exact same bank arrays as preceding random-k experiment,2005-2017',
        'validation_targets':['2018-01-01','2019-12-31'],
        'validation_history':'past-only history may precede2018; none of the scored future targets enter train',
        'synthetic_validation':'2018 retained validation +2019 formerly named test; both now validation',
        'test':'actual first21 trading days of the three E0 events, not built/read by training workers',
        'banks':{}}
    for name in ['real_train']+[f'{fid}_train' for fid in CASES+['H_historical']]:
        src=PREVIOUS/'banks'/f'{name}.npy';dest=banks/f'{name}.npy'
        assert sha(src)==old['banks'][name]['sha256']
        shutil.copyfile(src,dest)
        result['banks'][name]={**old['banks'][name],'source_bank':str(src),'identical_to_previous_training':True}
    frame=pd.read_csv(source['data'],parse_dates=['date'])
    frame=frame[frame.date<='2019-12-31']
    wide={key:frame.pivot(index='date',columns='tic',values=key)[k.TICKERS] for key in ('close','high','low')}
    dates=wide['close'].index
    prices=np.stack([wide[key].to_numpy() for key in ('close','high','low')],axis=-1)
    eligible=np.flatnonzero((dates>=pd.Timestamp('2018-01-01'))&(dates<=pd.Timestamp('2019-12-31')))
    lo,hi=int(eligible[0]),int(eligible[-1])
    starts=np.arange(lo,hi-20+1,21)
    # Preserve complete21-day windows and cover the requested validation tail.
    # The final appended window overlaps the preceding window by one day.
    if starts[-1]+20<hi:starts=np.r_[starts,hi-20]
    values=np.stack([prices[s-71:s+21] for s in starts])
    rounding=k.original.price_roundoff(values)
    np.save(banks/'real_validation.npy',values)
    result['banks']['real_validation']={'n':len(values),'sha256':sha(banks/'real_validation.npy'),
        'targets':[[str(dates[s].date()),str(dates[s+20].date())] for s in starts],
        'first_history':str(dates[starts[0]-71].date()),'target_days_scored':len(starts)*21,
        'unique_target_days':int(hi-lo+1),'repeated_target_days':int(len(starts)*21-(hi-lo+1)),
        'tail_days_insufficient_for_21':int(hi-(starts[-1]+20)),**rounding}
    for fid in CASES+['H_historical']:
        chunks=[];sources=[]
        for original_split in ('validation','test'):
            src=SOURCE/fid/original_split/'paths.npz'
            summary=json.loads((src.parent/'summary.json').read_text())
            assert summary['status']=='complete' and sha(src)==summary['artifacts_sha256']['paths.npz']
            with np.load(src,allow_pickle=False) as z:
                assert z['tickers'].tolist()==k.TICKERS
                anchors=dates.get_indexer(pd.to_datetime(z['anchor_dates']))
                assert (anchors>=70).all() and ((anchors+1)>=lo).all() and ((anchors+21)<=hi).all()
                history=np.stack([prices[a-70:a+1] for a in anchors])
                recorded=np.stack([z[f'history_{key}'][z['history_index']] for key in ('close','high','low')],axis=-1)
                np.testing.assert_allclose(history[:,-63:],recorded,rtol=1e-12,atol=1e-12)
                future=np.stack([z[key] for key in ('close','high','low')],axis=-1)
                chunk=np.concatenate([history,future],axis=1)
                k.original.price_roundoff(chunk);chunks.append(chunk)
                sources.append({'original_split':original_split,'new_split':'validation','path':str(src),
                    'sha256':sha(src),'n':len(chunk),'candidate_ids':z['candidate_id'].tolist(),
                    'anchor_dates':z['anchor_dates'].tolist(),'background_ids':z['background_id'].tolist()})
        values=np.concatenate(chunks);assert len(values)==400
        name=f'{fid}_validation';np.save(banks/f'{name}.npy',values)
        result['banks'][name]={'n':len(values),'sha256':sha(banks/f'{name}.npy'),'sources':sources}
    write_json(path,result)
    return result


class BatchVecEnv(DummyVecEnv):
    """Batch the same16 accounts; retain SB3 auto-reset/terminal-observation API."""
    def batched_obs(self):
        windows=np.stack([e.controller.prices(e.source,e.index)[21-e.k+e.day:71-e.k+e.day] for e in self.envs])
        return {'state':(windows.transpose(0,3,2,1)/windows[:,-1,:,0][:,None,:,None]).astype(np.float32),
                'last_action':np.stack([e.weights for e in self.envs]).astype(np.float32)}

    def step_wait(self):
        previous=np.stack([e.weights for e in self.envs])
        targets=k.action_weights(self.actions)
        ratios=np.stack([e.controller.prices(e.source,e.index)[71-e.k+e.day,:,0]/
                         e.controller.prices(e.source,e.index)[70-e.k+e.day,:,0] for e in self.envs])
        gross=np.column_stack([np.ones(len(self.envs)),ratios])
        factors,weights,costs,turnover=k.transact(previous,targets,gross)
        for i,e in enumerate(self.envs):
            before=e.wealth
            if e.day==e.k:e.prefix_wealth=e.wealth
            e.wealth*=float(factors[i]);e.weights=weights[i]
            prefix=e.day<e.k;synthetic=bool(e.source==1 and not prefix)
            e.prefix_days+=int(prefix);e.suffix_days+=int(not prefix)
            e.synthetic_days+=int(synthetic);e.real_days+=int(not synthetic)
            e.stale_pool_days+=int(e.generation_at_start<e.controller.generation)
            e.day+=1;done=e.day==e.k+21
            self.buf_rews[i]=100*np.log(float(factors[i]));self.buf_dones[i]=done
            info={'wealth':e.wealth,'previous_wealth':before,'cost_fraction':float(costs[i]),
                'turnover':float(turnover[i]),'exposure_change_from_trade':float(targets[i,1:].sum()-previous[i,1:].sum()),
                'source':e.source,'path_id':e.index,'k':e.k,'prefix':prefix,
                'pool_generation':e.generation_at_start,'TimeLimit.truncated':False}
            if done:
                e.completed[e.source]+=1;e.k_counts[e.k]+=1;e.k_sum+=e.k
                info['episode']={'r':100*np.log(e.wealth),'l':e.k+21,
                                 'suffix_r':100*np.log(e.wealth/e.prefix_wealth),'k':e.k}
            self.buf_infos[i]=info
        obs=self.batched_obs()
        for i,e in enumerate(self.envs):
            if self.buf_dones[i]:
                self.buf_infos[i]['terminal_observation']={key:value[i].copy() for key,value in obs.items()}
                reset_obs,self.reset_infos[i]=e.reset()
                for key in obs:obs[key][i]=reset_obs[key]
        for key in obs:self.buf_obs[key][:]=obs[key]
        return self._obs_from_buf(),np.copy(self.buf_rews),np.copy(self.buf_dones),deepcopy(self.buf_infos)


def worker(job_path, stop_after=None):
    return run_worker(
        job_path, stop_after, controller_cls=Controller, env_cls=PilotEnv,
        vec_cls=BatchVecEnv, extractor_cls=EIIEWindowExtractor, evaluate=evaluate,
        validation_row=validation_row, use_job_seed=True,
    )


def make_job(out,name,case,group,updates,repeat=1,pool=16,adaptive=None,seed=0,phase='pilot',threads=2):
    folder=Path(out)/'jobs'/f'{name}_seed{seed:02d}';folder.mkdir(parents=True,exist_ok=True)
    event=case.rsplit('_',2)[0] if case in CASES else case
    config={'name':folder.name,'case':case,'case_id':EVENTS.index(event),'group':group,'updates':updates,
        'repeat':repeat,'pool_size':pool,'banks':str(Path(out)/'banks'),'threads':threads,'seed':seed,
        'phase':phase,'k_max':21,'commission':FEE,'backend':'BatchVecEnv','source_code_sha256':sha(__file__), 'shared_sources':shared_sources(),
        'bank_manifest_sha256':sha(Path(out)/'banks/manifest.json')}
    if adaptive is not None:config['adaptive']=adaptive
    path=folder/'job.json'
    if path.exists():assert json.loads(path.read_text())==config
    else:write_json(path,config)
    return path


def run_jobs(out,jobs,workers,stage):
    write_json(Path(out)/'status.json',{'status':'running','stage':stage,'jobs':[str(p.parent) for p in jobs],
                                      'updated_utc':now()})
    def one(path):
        status=path.parent/'status.json'
        if status.exists() and json.loads(status.read_text())['status']=='complete':return path.parent.name,'cached'
        config=json.loads(path.read_text());threads=str(config['threads'])
        env={**os.environ,'OMP_NUM_THREADS':threads,'MKL_NUM_THREADS':threads,'OPENBLAS_NUM_THREADS':'1','NUMEXPR_NUM_THREADS':'1'}
        cmd=[sys.executable,'-u','-m','finrl.experiments.timediff_e0_multiseed','worker','--job',str(path)]
        with (path.parent/'training.log').open('a') as handle:
            subprocess.run(cmd,cwd=ROOT,env=env,stdout=handle,stderr=subprocess.STDOUT,check=True)
        return path.parent.name,'complete'
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(one,path) for path in jobs]
        for future in as_completed(futures):print(stage,*future.result(),flush=True)


def calibrate(out, workers, threads):
    lock = out / "D_parameters_locked.json"
    if lock.exists():
        return json.loads(lock.read_text())
    make_pilot = partial(make_job, threads=threads)
    controls = {case: make_pilot(out, f"{case}_C", case, "C", 8) for case in CASES}
    run_jobs(out, list(controls.values()), workers, "pilot_seed0_C")
    settings = calibrate_grid(out, controls, make_pilot, run_jobs, workers, multiseed=True)
    settings.update({
        "created_utc": now(), "selection_seed": 0, "main_seeds": SEEDS,
        "validation_target_bounds": ["2018-01-01", "2019-12-31"],
        "selection_metric": "mean paired21-day suffix reward over updates5..8; average cases before validation-target SE",
        "locked_before_main_seeds": True, "event_test_used_for_calibration": False,
        "validation_SE_is_selection_heuristic": "24 target windows; final two overlap one day; no market-independence claim",
        "pool_switch": "finish in-flight episodes; next natural reset, at most41 further steps per env",
    })
    write_json(lock, settings)
    return settings


def run(out,workers=8,threads=2):
    out=Path(out).resolve();out.mkdir(parents=True,exist_ok=True)
    cpus=list(range(9))+list(range(12,21));os.sched_setaffinity(0,cpus);os.nice(5)
    plan={'created_utc':now(),'cases':CASES,'main_seeds':SEEDS,'calibration_seed':0,
        'train_target_years':[2005,2017],'validation_target_dates':['2018-01-01','2019-12-31'],
        'test':'corresponding actual first21 trading days; cash start; onlyE0; no full-event static tests',
        'groups':['R','H','C','D'],'main_jobs':120,'main_updates':32,'interactions_per_main_job':32*BATCH,
        'pilot_updates':8,'k_max':21,'n_envs':16,'n_steps':504,'ppo_batch_size':504,'ppo_n_epochs':10,
        'workers':workers,'threads_per_worker':threads,'cpu_affinity':cpus,'cpu_cap_fraction':.75,
        'device':'cpu','backend':'BatchVecEnv','backend_validation':'matched reference accounts through reset/pool changes',
        'fee':FEE,'generator_lambda':.5,'synthetic_generation_seeds':'fixed existing paths shared across PPO seeds',
        'best_checkpoint_rule':'earliest maximum real validation suffix reward, including initialization',
        'secondary_checkpoint_rule':'final update32 sensitivity fixed before test',
        'uncertainty':'10 PPO seeds on the same three event paths; not10 independent markets or generator samples',
        'prior_seed0_event_results_previously_inspected':True,
        'module_sha256':sha(__file__),'random_k_dependency_sha256':sha(k.__file__),
        'original_helpers_sha256':sha(k.original.__file__), 'shared_sources':shared_sources()}
    save_plan(out, plan, __file__, hash_key="module_sha256")
    try:
        build_banks(out)
        settings=calibrate(out,workers,threads)
        adaptive={key:settings[key] for key in ['minimum_repeats','maximum_repeats','improvement_threshold','regression_threshold']}
        jobs=[]
        for seed in SEEDS:
            for event,case in zip(EVENTS,CASES):
                for group in ['R','H','C','D']:
                    logical=f'{event}_{group}' if group in ('R','H') else f'{case}_{group}'
                    jobs.append(make_job(out,logical,event if group in ('R','H') else case,group,32,
                        pool=settings['environment_pool_size'] if group=='D' else 16,
                        adaptive=adaptive if group=='D' else None,seed=seed,phase='main',threads=threads))
        assert len(jobs)==120
        write_json(out/'main_jobs.json',[str(path) for path in jobs])
        run_jobs(out,jobs,workers,'main_seeds1_to10')
        write_json(out/'training_complete.json',{'status':'complete','completed_utc':now(),'main_jobs':120})
        write_json(out/'status.json',{'status':'running','stage':'locked_checkpoint_event_test','updated_utc':now()})
        subprocess.run([sys.executable,'-u',str(ROOT/'scripts/finalize_timediff_e0_multiseed.py'),
                        '--out',str(out),'--workers',str(workers)],cwd=ROOT,check=True)
    except Exception as error:
        write_json(out/'status.json',{'status':'failed','error':str(error),'updated_utc':now()})
        raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    a=sub.add_parser('run');a.add_argument('--out',type=Path,default=DEFAULT_OUT);a.add_argument('--workers',type=int,default=8);a.add_argument('--threads',type=int,default=2)
    a=sub.add_parser('worker');a.add_argument('--job',type=Path,required=True);a.add_argument('--stop-after-update',type=int)
    a=sub.add_parser('prepare');a.add_argument('--out',type=Path,default=DEFAULT_OUT)
    args=p.parse_args()
    if args.command=='run':run(args.out,args.workers,args.threads)
    elif args.command=='worker':worker(args.job,args.stop_after_update)
    else:build_banks(args.out)
