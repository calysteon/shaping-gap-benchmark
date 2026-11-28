from dataclasses import dataclass,asdict
from pathlib import Path
import copy,hashlib,json,time
import numpy as np
from .api import checked_observation
from .io import append_json,write_json,sha,fingerprint,action_payload
from .learner import FrozenComponentLearner

@dataclass
class Config:
    seed:int=111
    arm:str='joint'
    updates:int=160
    batch_steps:int=1024
    checkpoint_every:int=20
    proposal_every:int=40
    learning_rate:float=.003
    calibration_steps:int=1024
    calibration_seed_start:int=7100000
    work_seed_start:int=7200000
    selection_seed_start:int=7300000
    selection_episodes:int=20
    protection_seed_start:int=7400000
    protection_episodes:int=20
    terminal_seed_start:int=7900000
    terminal_episodes:int=100
    protection_drop:int=1
    active_cap:int=4

def code_signature():
    here=Path(__file__).resolve().parent
    return fingerprint({str(p.relative_to(here)):sha(p) for p in sorted(here.rglob('*.py'))})

def metric_key(result):return (result['successes'],result['mean_return'])

def checked_step(step,count,spec):
    if not np.isfinite(step.reward):raise ValueError('Nonfinite task reward')
    if count>=spec.max_episode_steps and not step.terminated:
        step=copy.copy(step);step.terminated=True;step.success=False
        step.info={**step.info,'harness_truncation':True}
    return step

def evaluate(factory,learner,seeds,trace=True):
    """Read-only evaluation. No update/proposal method is invoked here."""
    task=factory();before=learner.signature();rows=[];start=time.perf_counter();total_steps=total_ticks=0
    try:
        for seed in seeds:
            obs=checked_observation(task.reset(seed),task.spec);actions=[];reward=0.;ticks=0;steps=0
            digest=hashlib.sha256()
            while True:
                digest.update(obs.tobytes());action,_,_=learner.act(obs,False,None)
                actions.append(action);steps+=1;transition=checked_step(task.step(action),steps,task.spec)
                reward+=float(transition.reward);ticks+=transition.ticks
                if transition.terminated:break
                obs=checked_observation(transition.observation,task.spec)
            row={'seed':int(seed),'success':bool(transition.success),'return':reward,'steps':steps,'ticks':ticks,
                 'observation_sha256':digest.hexdigest()}
            if trace:row['actions']=[action_payload(a) for a in actions]
            rows.append(row);total_steps+=steps;total_ticks+=ticks
    finally:task.close()
    if learner.signature()!=before:raise RuntimeError('Evaluation changed the executable policy')
    return {'episodes':rows,'successes':sum(r['success'] for r in rows),'success_rate':float(np.mean([r['success'] for r in rows])),
            'mean_return':float(np.mean([r['return'] for r in rows])),'steps':total_steps,'ticks':total_ticks,
            'wall_seconds':time.perf_counter()-start,'policy_signature':before,'read_only':True}

class Harness:
    """Run an exploratory worker while retaining a development-gated deployment.

    Task-specific behavior lives in the adapter; component acquisition lives in
    the learner. Calibration, work, selection, protection and terminal seeds are
    separate. Terminal evaluation is deliberately absent from this class.
    """
    def __init__(self,out,factory,config,learner,retained,metadata):
        self.out=Path(out);self.factory=factory;self.config=config;self.learner=learner;self.retained=retained;self.meta=metadata
        self.rng=np.random.default_rng();self.rng.bit_generator.state=self.meta['rng_state']

    @classmethod
    def create(cls,out,factory,config,task_name,learner_type=FrozenComponentLearner):
        out=Path(out);out.mkdir(parents=True,exist_ok=False)
        for d in ['current','snapshots','events']: (out/d).mkdir()
        task=factory();spec=task.spec;task.close()
        if any(getattr(config,k)<1 for k in ['updates','batch_steps','checkpoint_every','proposal_every','calibration_steps','selection_episodes','protection_episodes','terminal_episodes']):
            raise ValueError('Harness work and evaluation limits must be positive')
        if config.calibration_steps>10000:raise ValueError('Calibration exceeds its declared seed/experience window')
        if config.arm not in ['joint','interface']:raise ValueError('Unknown acquisition arm')
        if config.active_cap!=4:raise ValueError('Included fragment learner declares exactly four active slots')
        windows=[(config.calibration_seed_start,config.calibration_seed_start+10000),
                 (config.work_seed_start,config.work_seed_start+100000),
                 (config.selection_seed_start,config.selection_seed_start+config.selection_episodes),
                 (config.protection_seed_start,config.protection_seed_start+config.protection_episodes),
                 (config.terminal_seed_start,config.terminal_seed_start+config.terminal_episodes)]
        for i,(a,b) in enumerate(windows):
            for c,d in windows[:i]:
                if max(a,c)<min(b,d):raise ValueError('Experience/development/terminal seed windows overlap')
        start=time.perf_counter();rng=np.random.default_rng(config.seed);task=factory()
        seed=config.calibration_seed_start;obs=checked_observation(task.reset(seed),spec)
        images=[];steps=ticks=episodes=0
        try:
            while len(images)<config.calibration_steps:
                images.append(obs.copy());action=task.sample_action(rng) if hasattr(task,'sample_action') else int(rng.integers(len(spec.actions)))
                steps+=1;transition=checked_step(task.step(action),steps,spec);ticks+=transition.ticks
                if transition.terminated:
                    episodes+=1;seed+=1;obs=checked_observation(task.reset(seed),spec);steps=0
                else:obs=checked_observation(transition.observation,spec)
        finally:task.close()
        learner=learner_type.initialize(np.array(images),len(spec.actions),config.seed)
        retained=learner.clone();rng=np.random.default_rng(config.seed+1000)
        metadata={'format_version':1,'task_factory':task_name,'task_spec':spec.payload(),'task_signature':spec.signature,
          'config':asdict(config),'code_signature':code_signature(),'immutable_signature':learner.immutable_signature(),
          'learner_factory':learner_type.__module__+':'+learner_type.__name__,
          'update':0,'next_work_seed':config.work_seed_start,'rng_state':rng.bit_generator.state,
          'retained_key':None,'protection_peak':0,'recent_episodes':[],'accepted_rebindings':0,'attempted_rebindings':0,
          'retained_updates':0,'last_snapshot':'snapshots/u0000.npz',
          'costs':{'calibration':{'steps':len(images),'ticks':ticks,'episodes':episodes,'wall_seconds':time.perf_counter()-start},
                   'work':{'steps':0,'ticks':0,'episodes':0,'wall_seconds':0.},
                   'selection':{'steps':0,'ticks':0,'episodes':0,'wall_seconds':0.},
                   'protection':{'steps':0,'ticks':0,'episodes':0,'wall_seconds':0.},
                   'proposal':{'steps':0,'ticks':0,'episodes':0,'wall_seconds':0.},
                   'learning_wall_seconds':0.,'profiling_wall_seconds':0.,'session_wall_seconds':0.}}
        result=cls(out,factory,config,learner,retained,metadata)
        initial_selection=result._evaluate(learner,'selection');initial_guard=result._evaluate(learner,'protection')
        result.meta['retained_key']=list(metric_key(initial_selection));result.meta['protection_peak']=initial_guard['successes']
        write_json(out/'initial-selection.json',initial_selection);write_json(out/'initial-protection.json',initial_guard)
        learner.save(out/'initial.npz');retained.save(out/'snapshots/u0000.npz')
        append_json(out/'snapshots.jsonl',{'update':0,'path':'snapshots/u0000.npz','policy_signature':retained.signature(),'work_steps':0,'work_ticks':0})
        result._save();return result

    @classmethod
    def resume(cls,out,factory):
        out=Path(out);manifest=json.loads((out/'current/manifest.json').read_text())
        for name,digest in manifest['files_sha256'].items():
            if sha(out/'current'/name)!=digest:raise ValueError('Saved state is incomplete or corrupted: '+name)
        meta=json.loads((out/'current/session.json').read_text());config=Config(**meta['config'])
        task=factory();spec=task.spec;task.close()
        if spec.signature!=meta['task_signature']:raise ValueError('Task adapter contract differs from saved state')
        if code_signature()!=meta['code_signature']:raise ValueError('Harness code differs from saved state; explicit migration required')
        import importlib
        module,name=meta['learner_factory'].split(':',1);kind=getattr(importlib.import_module(module),name)
        learner=kind.load(out/'current/worker.npz')
        retained=kind.load(out/'current/retained.npz',shared=learner)
        if learner.immutable_signature()!=meta['immutable_signature']:raise ValueError('Frozen source or fixed interface changed')
        learner.restore_counters(meta['learner_counters'])
        return cls(out,factory,config,learner,retained,meta)

    def _charge(self,category,result):
        cost=self.meta['costs'][category]
        for key in ['steps','ticks','wall_seconds']:cost[key]+=result[key]
        cost['episodes']+=len(result['episodes'])

    def _evaluate(self,learner,category,seeds=None):
        if seeds is None:
            prefix='selection' if category in ['selection','proposal'] else 'protection'
            start=getattr(self.config,prefix+'_seed_start');count=getattr(self.config,prefix+'_episodes')
            seeds=range(start,start+count)
        result=evaluate(self.factory,learner,seeds)
        self._charge(category,result);return result

    def _collect(self):
        start=time.perf_counter();task=self.factory();spec=task.spec;rows=[];episodes=[];ticks=0
        try:
            while len(rows)<self.config.batch_steps:
                seed=self.meta['next_work_seed']
                if seed>=self.config.work_seed_start+100000:raise RuntimeError('Declared work-seed window exhausted')
                obs=checked_observation(task.reset(seed),spec);episode_steps=0;total=0.;episode_ticks=0
                while True:
                    action,logp,value=self.learner.act(obs,True,self.rng);episode_steps+=1
                    transition=checked_step(task.step(action),episode_steps,spec)
                    rows.append((obs.copy(),action,logp,value,float(transition.reward)/spec.reward_scale,transition.terminated))
                    total+=transition.reward;episode_ticks+=transition.ticks;ticks+=transition.ticks
                    if transition.terminated:break
                    obs=checked_observation(transition.observation,spec)
                record={'seed':seed,'success':bool(transition.success),'return':float(total),'steps':episode_steps,'ticks':episode_ticks}
                episodes.append(record);append_json(self.out/'work-episodes.jsonl',record)
                self.meta['next_work_seed']+=1
        finally:task.close()
        # End at a task boundary: resuming needs no hidden environment state.
        if len(rows)>self.config.batch_steps+spec.max_episode_steps:raise RuntimeError('Experience buffer bound exceeded')
        observations=np.array([r[0] for r in rows]);actions=[r[1] for r in rows];logs=np.array([r[2] for r in rows]);values=np.array([r[3] for r in rows])
        advantages=np.zeros(len(rows));running=0.
        for i in reversed(range(len(rows))):
            next_value=0. if i==len(rows)-1 else values[i+1]
            delta=rows[i][4]+.99*next_value*(not rows[i][5])-values[i]
            running=delta+.99*.95*(not rows[i][5])*running;advantages[i]=running
        self.meta['recent_episodes']=(self.meta['recent_episodes']+episodes)[-100:]
        self.meta['costs']['work']['steps']+=len(rows);self.meta['costs']['work']['ticks']+=ticks
        self.meta['costs']['work']['episodes']+=len(episodes);self.meta['costs']['work']['wall_seconds']+=time.perf_counter()-start
        return (observations,actions,logs,advantages,advantages+values)

    def _checkpoint(self,batch):
        update=self.meta['update'];selection=self._evaluate(self.learner,'selection');trials=[]
        if self.config.arm=='joint' and update%self.config.proposal_every==0:
            t=time.perf_counter();proposals=self.learner.proposals(batch,self.out/'events',update)
            self.meta['costs']['profiling_wall_seconds']+=time.perf_counter()-t
            for candidate,configuration in proposals:
                metric=self._evaluate(candidate,'proposal');trials.append((candidate,configuration,metric))
                self.meta['attempted_rebindings']+=1
            if trials:
                winner=max(trials,key=lambda t:metric_key(t[2]))
                if metric_key(winner[2])>metric_key(selection):
                    self.learner=winner[0];selection=winner[2];self.meta['accepted_rebindings']+=1
        selection_improved=metric_key(selection)>tuple(self.meta['retained_key'])
        guard=None;accepted=False;reason='no_selection_improvement'
        if selection_improved:
            guard=self._evaluate(self.learner,'protection')
            if guard['successes']>=self.meta['protection_peak']-self.config.protection_drop:
                self.retained=self.learner.clone();self.meta['retained_key']=list(metric_key(selection))
                self.meta['protection_peak']=max(self.meta['protection_peak'],guard['successes'])
                self.meta['retained_updates']+=1;accepted=True;reason='selection_improvement_and_protection_pass'
            else:reason='protection_regression'
        if self.learner.immutable_signature()!=self.meta['immutable_signature'] or self.retained.immutable_signature()!=self.meta['immutable_signature']:
            raise RuntimeError('Construction changed frozen source or fixed arrays')
        if self.learner.state_bytes()['active_components']>self.config.active_cap:raise RuntimeError('Active component cap exceeded')
        path=f'snapshots/u{update:04d}.npz';self.retained.save(self.out/path);self.meta['last_snapshot']=path
        snapshot={'update':update,'path':path,'policy_signature':self.retained.signature(),
                  'work_steps':self.meta['costs']['work']['steps'],'work_ticks':self.meta['costs']['work']['ticks']}
        append_json(self.out/'snapshots.jsonl',snapshot)
        event={'update':update,'selection':selection,'protection':guard,'retention_accepted':accepted,'reason':reason,
               'retained_key':self.meta['retained_key'],'protection_peak':self.meta['protection_peak'],
               'rebindings':[{'configuration':c,'metric':m} for _,c,m in trials],
               'retained_policy_signature':self.retained.signature(),'state_bytes':self.learner.state_bytes()}
        write_json(self.out/'events'/f'gate-{update:04d}.json',event)
        return {'retention_accepted':accepted,'retention_reason':reason,'selection_successes':selection['successes'],
                'protection_successes':None if guard is None else guard['successes']}

    def _save(self):
        self.meta['rng_state']=self.rng.bit_generator.state
        self.meta['learner_counters']=self.learner.counters()
        self.meta['worker_signature']=self.learner.signature();self.meta['retained_signature']=self.retained.signature()
        self.meta['state_bytes']=self.learner.state_bytes()
        self.learner.save(self.out/'current/worker.npz');self.retained.save(self.out/'current/retained.npz')
        write_json(self.out/'current/session.json',self.meta)
        write_json(self.out/'current/manifest.json',{'files_sha256':{n:sha(self.out/'current'/n) for n in ['worker.npz','retained.npz','session.json']},
                                                  'task_signature':self.meta['task_signature']})

    def run(self,stop_after=None):
        end=min(self.config.updates,stop_after if stop_after is not None else self.config.updates)
        session_start=time.perf_counter()
        while self.meta['update']<end:
            batch=self._collect();t=time.perf_counter();loss=self.learner.update(batch,self.rng,self.config.learning_rate)
            self.meta['costs']['learning_wall_seconds']+=time.perf_counter()-t;self.meta['update']+=1
            row={'update':self.meta['update'],'loss':loss,'work_steps':self.meta['costs']['work']['steps'],
                 'work_ticks':self.meta['costs']['work']['ticks'],'recent_work_success_rate':float(np.mean([r['success'] for r in self.meta['recent_episodes']])),
                 'active_components':self.learner.state_bytes()['active_components']}
            if self.meta['update']%self.config.checkpoint_every==0 or self.meta['update']==self.config.updates:
                row.update(self._checkpoint(batch));print(json.dumps(row),flush=True)
            if self.learner.immutable_signature()!=self.meta['immutable_signature']:raise RuntimeError('Immutable-array violation')
            append_json(self.out/'progress.jsonl',row);self._save()
        self.meta['costs']['session_wall_seconds']+=time.perf_counter()-session_start;self._save()
        if self.meta['update']==self.config.updates:
            files=['initial.npz','snapshots.jsonl','current/worker.npz','current/retained.npz','current/session.json']
            files+=[r['path'] for r in map(json.loads,(self.out/'snapshots.jsonl').read_text().splitlines())]
            write_json(self.out/'adaptation-seal.json',{'files_sha256':{n:sha(self.out/n) for n in files},
               'terminal_seed_start':self.config.terminal_seed_start,'terminal_episodes':self.config.terminal_episodes,
               'terminal_results_not_available_during_adaptation':True,'task_signature':self.meta['task_signature'],
               'immutable_signature':self.meta['immutable_signature'],'code_signature':self.meta['code_signature']})
        return self.meta
