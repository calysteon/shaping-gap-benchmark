"""Post-pilot, no-fit causal interventions on sealed retained constructions."""
from pathlib import Path
import argparse,json,time,hashlib
import numpy as np
from core import Bank,Policy,digest
from doom import evaluate,dump

HERE=Path(__file__).resolve().parent
CASES=[(71,'intact-002','repair-001'),(72,'intact-seed72','repair-seed72'),(73,'intact-seed73','repair-seed73')]

def main(args):
    out=Path(args.out);out.mkdir(parents=True,exist_ok=False)
    dump(out/'protocol.json',dict(status='Post-pilot diagnostic; declared before these interventions, after original held-out results',
        interventions=['retained pair','disable recruited components; keep acquired map','keep recruited components; replace map with identity'],
        episodes=100,seed_start=900000,no_fitting=True,no_candidate_selection=True))
    start=time.perf_counter();rows=[]
    for seed,base,repair in CASES:
        root=HERE.parent/'data'/f'seed{seed}'/'training';r=HERE.parent/'data'/f'seed{seed}'/'repair'
        bank=Bank.from_file(r/'surviving-bank.npz');scaler=dict(np.load(root/'pixels.npz'))
        original=Policy.load(root/'intact.npz',Bank.from_file(root/'bank.npz'))
        retained=Policy.load(r/'guided-replacement.npz',bank)
        recruited=set(map(int,retained.active))-set(map(int,original.active))
        fixed=digest(retained.p)
        for arm in ['retained','recruits-off','map-off']:
            currentbank=bank.without(recruited) if arm=='recruits-off' else bank
            p=Policy.load(r/'guided-replacement.npz',currentbank)
            if arm=='recruits-off':p.disabled|=recruited
            if arm=='map-off':p.A=np.eye(len(p.active));p.offset=np.zeros(len(p.active))
            result=evaluate(p,scaler,range(900000,900100))
            assert digest(p.p)==fixed
            dump(out/f'seed{seed}-{arm}.json',result)
            row=dict(seed=seed,arm=arm,recruited=sorted(recruited),kill_rate=result['kill_rate'],mean_return=result['mean_return'])
            rows.append(row);print(json.dumps(row),flush=True)
    dump(out/'summary.json',dict(rows=rows,wall_seconds=time.perf_counter()-start,
         no_parameter_fits_or_selection=True,all_adapter_and_readout_hashes_unchanged=True))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);main(p.parse_args())
