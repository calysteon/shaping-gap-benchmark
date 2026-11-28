from pathlib import Path
import argparse,importlib,json
from .core import Harness,Config,evaluate
from .learner import FrozenComponentLearner
from .tasks import task_factory
from .evaluation import terminal_evaluation,learner_class
from .verification import verify

def main():
    p=argparse.ArgumentParser(description='Deploy a compatible acquisition learner into a task adapter.')
    sub=p.add_subparsers(dest='command',required=True)
    run=sub.add_parser('run');run.add_argument('--task',default='operators');run.add_argument('--learner',default='auto');run.add_argument('--out',type=Path,required=True)
    run.add_argument('--seed',type=int,default=111);run.add_argument('--arm',choices=['joint','interface'],default='joint')
    for name in ['updates','batch-steps','checkpoint-every','proposal-every','calibration-steps','selection-episodes','protection-episodes','terminal-episodes','stop-after']:
        run.add_argument('--'+name,type=int)
    resume=sub.add_parser('resume');resume.add_argument('--run',type=Path,required=True);resume.add_argument('--stop-after',type=int)
    for name in ['evaluate','verify','status','play']:
        cmd=sub.add_parser(name);cmd.add_argument('--run',type=Path,required=True)
        if name=='verify':cmd.add_argument('--no-replay',action='store_true')
        if name=='play':cmd.add_argument('--episodes',type=int,default=3);cmd.add_argument('--seed',type=int,default=8000000);cmd.add_argument('--visible',action='store_true')
    a=p.parse_args()
    if a.command=='run':
        cfg=Config(seed=a.seed,arm=a.arm)
        if a.task.startswith('operators'):
            cfg.updates=4;cfg.batch_steps=12;cfg.checkpoint_every=1;cfg.proposal_every=1
            cfg.calibration_steps=16;cfg.selection_episodes=12;cfg.protection_episodes=12;cfg.terminal_episodes=60
        for name in ['updates','batch_steps','checkpoint_every','proposal_every','calibration_steps','selection_episodes','protection_episodes','terminal_episodes']:
            if getattr(a,name) is not None:setattr(cfg,name,getattr(a,name))
        kind=FrozenComponentLearner
        if a.learner=='auto' and a.task.startswith('operators'):
            from .operator_learner import InterferenceLearner
            kind=InterferenceLearner
        elif a.learner!='auto':kind=learner_class(a.learner)
        harness=Harness.create(a.out,task_factory(a.task),cfg,a.task,kind);harness.run(a.stop_after)
    elif a.command=='resume':
        meta=json.loads((a.run/'current/session.json').read_text())
        Harness.resume(a.run,task_factory(meta['task_factory'])).run(a.stop_after)
    elif a.command=='evaluate':
        result=terminal_evaluation(a.run)
        print(json.dumps({k:result[k] for k in ['initial_successes','final_successes','success_delta','terminal_episodes','read_only_evaluation']},indent=2))
    elif a.command=='verify':print(json.dumps(verify(a.run,not a.no_replay),indent=2))
    elif a.command=='status':
        m=json.loads((a.run/'current/session.json').read_text())
        print(json.dumps({k:m[k] for k in ['task_factory','learner_factory','update','retained_key','retained_updates','state_bytes','costs']},indent=2))
    elif a.command=='play':
        m=json.loads((a.run/'current/session.json').read_text());kind=learner_class(m['learner_factory']);learner=kind.load(a.run/'current/retained.npz')
        factory=task_factory(m['task_factory'])
        if a.visible and m['task_factory']=='doom':
            from .tasks import DoomBasicTask
            factory=lambda:DoomBasicTask(visible=True)
        print(json.dumps(evaluate(factory,learner,range(a.seed,a.seed+a.episodes)),indent=2))

if __name__=='__main__':main()
