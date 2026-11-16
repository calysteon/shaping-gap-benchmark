"""Fresh-process replay and declared post-acquisition interventions; no fitting."""
from pathlib import Path
import argparse, json, hashlib, time, platform
import numpy as np
from construct import Construction
from substrate import Bank,digest
from environment import evaluate,dump

class Intervention:
    def __init__(self,policy,kind):self.policy,self.kind=policy,kind
    def forward(self,X):
        if self.kind=='blank_pixels':X=np.zeros_like(X)
        if self.kind!='zero_source':return self.policy.forward(X)
        X=np.atleast_2d(X);f=np.repeat(self.policy.p['o'][None],len(X),axis=0)
        logits=f@self.policy.fixed['W']+self.policy.fixed['b'];logits-=logits.max(1,keepdims=True)
        p=np.exp(logits);p/=p.sum(1,keepdims=True)
        return p,f@self.policy.p['c']+self.policy.p['d'][0]

def run(args):
    root=Path(args.run);out=Path(args.out);out.mkdir(parents=True,exist_ok=False)
    bank=Bank.from_file(root/'bank.npz');scaler=dict(np.load(root/'pixels.npz'))
    initial=Construction.load(root/'initial.npz',bank);retained=Construction.load(root/'retained.npz',bank)
    seal=json.loads((root/'acquisition-seal.json').read_text());seeds=range(980000,980100)
    assert bank.seal==seal['bank_hash'];assert digest(initial.fixed)==digest(retained.fixed)==seal['fixed_hash']
    for name in ['initial','retained']:
        assert hashlib.sha256((root/f'{name}.npz').read_bytes()).hexdigest()==seal[f'{name}_sha256']
    recorded=json.loads((root/'terminal.json').read_text())['results'];replayed={}
    for name,policy in [('initial',initial),('retained',retained)]:
        result=evaluate(policy,scaler,seeds);assert result['episodes']==recorded[name]['episodes']
        replayed[name]=result;dump(out/f'replay-{name}.json',result)
    interventions={}
    if args.interventions:
        reverted=Construction(bank,retained.fixed,retained.p,initial.active)
        input_revert=Construction(bank,retained.fixed,retained.p,retained.active)
        input_revert.p['R']=initial.p['R'].copy();input_revert.p['r']=initial.p['r'].copy()
        output_revert=Construction(bank,retained.fixed,retained.p,retained.active)
        output_revert.p['A']=initial.p['A'].copy();output_revert.p['o']=initial.p['o'].copy()
        for name,policy in [('initial_bindings',reverted),('initial_input_interface',input_revert),
                           ('initial_output_interface',output_revert),
                           ('zero_source',Intervention(retained,'zero_source')),
                           ('blank_pixels',Intervention(retained,'blank_pixels'))]:
            r=evaluate(policy,scaler,seeds);interventions[name]=r;dump(out/f'{name}.json',r)
    assert bank.seal==digest(bank.p);assert digest(retained.fixed)==seal['fixed_hash']
    summary=dict(exact_replayed_episode_records=200,source_unchanged=True,fixed_interfaces_unchanged=True,
        initial_active=initial.active.tolist(),retained_active=retained.active.tolist(),
        replay_rates={k:v['kill_rate'] for k,v in replayed.items()},
        intervention_rates={k:v['kill_rate'] for k,v in interventions.items()},
        intervention_episodes=sum(len(v['episodes']) for v in interventions.values()),
        interpretation='Post-acquisition interventions without fitting; all outcomes reported, no universal necessity assumed.',
        environment=dict(python=platform.python_version(),platform=platform.platform(),numpy=np.__version__))
    dump(out/'verification.json',summary);print(json.dumps(summary),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--out',required=True)
    p.add_argument('--interventions',action='store_true');run(p.parse_args())
