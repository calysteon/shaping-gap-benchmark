from pathlib import Path
import importlib,json
from .core import evaluate
from .io import sha,write_json
from .tasks import task_factory

def learner_class(name):
    module,kind=name.split(':',1);return getattr(importlib.import_module(module),kind)

def terminal_evaluation(root):
    root=Path(root);destination=root/'terminal.json'
    if destination.exists():raise FileExistsError('Terminal outcomes already recorded; verification replays them without overwrite')
    seal=json.loads((root/'adaptation-seal.json').read_text())
    for name,digest in seal['files_sha256'].items():
        if sha(root/name)!=digest:raise ValueError('Adaptation artifact changed after its seal: '+name)
    session=json.loads((root/'current/session.json').read_text());factory=task_factory(session['task_factory'])
    cls=learner_class(session['learner_factory']);snapshots=list(map(json.loads,(root/'snapshots.jsonl').read_text().splitlines()))
    seeds=range(seal['terminal_seed_start'],seal['terminal_seed_start']+seal['terminal_episodes']);records=[]
    for snapshot in snapshots:
        learner=cls.load(root/snapshot['path'])
        if learner.immutable_signature()!=seal['immutable_signature']:raise ValueError('Snapshot immutable arrays mismatch')
        result=evaluate(factory,learner,seeds)
        records.append({'update':snapshot['update'],'path':snapshot['path'],'work_steps':snapshot['work_steps'],
                        'work_ticks':snapshot['work_ticks'],'result':result,'state_bytes':learner.state_bytes()})
        print(json.dumps({'update':snapshot['update'],'terminal_successes':result['successes'],'episodes':len(result['episodes'])}),flush=True)
    initial,final=records[0]['result'],records[-1]['result']
    answer={'task_factory':session['task_factory'],'task_signature':session['task_signature'],
            'controller_seed':session['config']['seed'],'arm':session['config']['arm'],'snapshots':records,
            'initial_successes':initial['successes'],'final_successes':final['successes'],
            'success_delta':final['successes']-initial['successes'],'terminal_episodes':len(final['episodes']),
            'terminal_work':{'episodes':sum(len(r['result']['episodes']) for r in records),
                            'steps':sum(r['result']['steps'] for r in records),'ticks':sum(r['result']['ticks'] for r in records),
                            'wall_seconds':sum(r['result']['wall_seconds'] for r in records)},
            'adaptation_seal_sha256':sha(root/'adaptation-seal.json'),'read_only_evaluation':True}
    write_json(destination,answer);return answer
