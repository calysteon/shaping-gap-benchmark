from pathlib import Path
import json
import numpy as np
from .io import sha,write_json,action_from_payload
from .evaluation import learner_class
from .tasks import task_factory
from .api import checked_observation

def verify(root,replay=True):
    root=Path(root);seal=json.loads((root/'adaptation-seal.json').read_text())
    for name,digest in seal['files_sha256'].items():assert sha(root/name)==digest,name
    session=json.loads((root/'current/session.json').read_text());cls=learner_class(session['learner_factory'])
    snapshots=list(map(json.loads,(root/'snapshots.jsonl').read_text().splitlines()))
    for snapshot in snapshots:
        learner=cls.load(root/snapshot['path'])
        assert learner.immutable_signature()==seal['immutable_signature']
        assert learner.signature()==snapshot['policy_signature']
        assert learner.state_bytes()['active_components']<=session['config']['active_cap']
    guard_peak=json.loads((root/'initial-protection.json').read_text())['successes']
    previous_key=(json.loads((root/'initial-selection.json').read_text())['successes'],json.loads((root/'initial-selection.json').read_text())['mean_return'])
    previous_signature=snapshots[0]['policy_signature'];accepted=0
    for event_path in sorted((root/'events').glob('gate-*.json')):
        event=json.loads(event_path.read_text())
        if event['retention_accepted']:
            assert (event['selection']['successes'],event['selection']['mean_return'])>previous_key
            assert event['protection']['successes']>=guard_peak-session['config']['protection_drop']
            previous_key=tuple(event['retained_key']);guard_peak=max(guard_peak,event['protection']['successes']);accepted+=1
        else:assert event['retained_policy_signature']==previous_signature
        previous_signature=event['retained_policy_signature']
        for record in event['selection']['episodes']:
            assert session['config']['selection_seed_start']<=record['seed']<session['config']['selection_seed_start']+session['config']['selection_episodes']
        if event['protection']:
            for record in event['protection']['episodes']:
                assert session['config']['protection_seed_start']<=record['seed']<session['config']['protection_seed_start']+session['config']['protection_episodes']
    episodes=0;action_error=0.
    if replay and (root/'terminal.json').exists():
        terminal=json.loads((root/'terminal.json').read_text());final=terminal['snapshots'][-1]
        learner=cls.load(root/final['path']);task=task_factory(session['task_factory'])()
        try:
            for record in final['result']['episodes']:
                observation=checked_observation(task.reset(record['seed']),task.spec);reward=0.;steps=0;digest=__import__('hashlib').sha256()
                for encoded in record['actions']:
                    digest.update(observation.tobytes());action=action_from_payload(encoded)
                    predicted,_,_=learner.act(observation,False,None)
                    if isinstance(action,np.ndarray):
                        error=float(np.max(abs(predicted-action)));action_error=max(action_error,error);assert error<1e-10
                    else:assert action==predicted
                    outcome=task.step(action);steps+=1;reward+=outcome.reward
                    if outcome.terminated:break
                    observation=checked_observation(outcome.observation,task.spec)
                assert steps==record['steps'] and abs(reward-record['return'])<1e-10
                assert outcome.terminated and bool(outcome.success)==record['success']
                assert digest.hexdigest()==record['observation_sha256']
                episodes+=1
        finally:task.close()
    answer={'passed':True,'immutable_snapshots':len(snapshots),'retention_gates_checked':len(list((root/'events').glob('gate-*.json'))),
            'accepted_gates':accepted,'rejected_gates_preserve_deployment':True,'terminal_replay_episodes':episodes,
            'maximum_replayed_action_error':action_error,'source_and_fixed_arrays_unchanged':True}
    write_json(root/'VERIFICATION.json',answer);return answer
