"""Re-run all held-out game episodes using the standalone saved assets."""
from pathlib import Path
import argparse,json,time
import numpy as np
from core import Bank,Policy,digest
from doom import evaluate,dump

HERE=Path(__file__).resolve().parent

def main(args):
    start=time.perf_counter();allresults=[]
    seeds=[71,72,73] if args.replica=='all' else [int(args.replica)]
    for seed in seeds:
        asset=HERE.parent/'assets' if seed==71 else HERE.parent/'assets'/f'seed{seed}'
        resultdir=HERE.parent/'data'/f'seed{seed}'
        full=Bank.from_file(asset/'bank.npz');surviving=Bank.from_file(asset/'surviving-bank.npz')
        seal=json.loads((resultdir/'pre-test-seal.json').read_text())
        forbidden=set(seal['disabled']);assert not forbidden.intersection(surviving.p['ids'])
        scaler=dict(np.load(asset/'pixels.npz'))
        for name in ['intact','damaged','interface-only','random-replacement','guided-replacement']:
            policy=Policy.load(asset/f'{name}.npz',full if name=='intact' else surviving)
            assert digest(policy.p)==seal['frozen_adapter_and_action_readout_sha256']
            actual=evaluate(policy,scaler,range(900000,900100));recorded=json.loads((resultdir/f'test-{name}.json').read_text())
            assert actual['episodes']==recorded['episodes'],(seed,name)
            row=dict(controller_seed=seed,arm=name,kill_rate=actual['kill_rate'],mean_return=actual['mean_return'],exact_episode_match=True)
            print(json.dumps(row),flush=True);allresults.append(row)
    out=Path(args.out);out.parent.mkdir(parents=True,exist_ok=True)
    dump(out,dict(passed=True,episode_pairs=100*len(allresults),results=allresults,wall_seconds=time.perf_counter()-start))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--replica',choices=['all','71','72','73'],default='all');p.add_argument('--out',default='runs/replay.json')
    main(p.parse_args())
