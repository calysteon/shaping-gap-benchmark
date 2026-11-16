"""Independent source-coordinate check, immutable artifacts, and game replays."""
from pathlib import Path
import argparse,json,time,hashlib
import numpy as np
from core import Bank,Policy,digest
from doom import Environment,evaluate,dump,SOURCE


def main(args):
    root=Path(args.parent); repair=Path(args.repair);out=Path(args.out);out.mkdir(parents=True,exist_ok=False)
    start=time.perf_counter();full=Bank(dict(np.load(root/'bank.npz')))
    surviving=Bank(dict(np.load(repair/'surviving-bank.npz')))
    seal=json.loads((repair/'pre-test-seal.json').read_text());forbidden=set(seal['disabled'])
    assert not forbidden.intersection(surviving.p['ids'])
    for name,sha in seal['artifacts'].items():assert hashlib.sha256((repair/name).read_bytes()).hexdigest()==sha
    original=Policy.load(root/'intact.npz',full);s=np.load(repair/'pre-lesion-history.npz')['s'][::17]
    with np.load(SOURCE) as z:
        # Reconstruct the ORIGINAL 1024-wide affine inputs and native dot products.
        x=z['anchor']+s@(z['B']@z['V']).T
        r=np.sqrt(np.mean(x*x,1)[:,None]+z['bank_eps'][None])
        g=(x@z['bank_G'].T)/r;u=(x@z['bank_U'].T)/r
        expected=g/(1+np.exp(np.clip(-g,-60,60)))*u
    actual=full.native(s,full.p['ids']);relative=float(np.linalg.norm(actual-expected)/max(np.linalg.norm(expected),1e-20))
    maximum=float(np.max(abs(actual-expected)));assert relative<1e-10
    scaler=dict(np.load(root/'pixels.npz'));results={}
    for name in ['intact','damaged','interface-only','random-replacement','guided-replacement']:
        policy=original if name=='intact' else Policy.load(repair/f'{name}.npz',surviving)
        assert digest(policy.p)==seal['frozen_adapter_and_action_readout_sha256']
        if name not in ['intact','damaged','interface-only']:assert not forbidden.intersection(policy.active)
        before=policy.bank.calls
        result=evaluate(policy,scaler,range(900000,900100))
        recorded=json.loads((repair/f'test-{name}.json').read_text())
        assert result['episodes']==recorded['episodes'],name
        results[name]=dict(kill_rate=result['kill_rate'],mean_return=result['mean_return'],
                          exact_episode_reproduction=True,native_calls=policy.bank.calls-before)
    # Sensory-dependence control. Keep policy, game, seeds unchanged; only blank the image.
    blank={}
    class BlankEnvironment(Environment):
        def image(self):return np.zeros_like(super().image())
    for name in ['intact','guided-replacement']:
        policy=original if name=='intact' else Policy.load(repair/f'{name}.npz',surviving)
        env=BlankEnvironment();blank[name]=evaluate(policy,scaler,range(900000,900100),env);env.close()
        dump(out/f'blank-{name}.json',blank[name])
    dump(out/'verification.json',dict(source_coordinate_relative_error=relative,
         source_coordinate_max_absolute_error=maximum,removed_rows_absent=True,
         adapter_and_readout_hashes_match=True,pre_test_artifact_hashes_match=True,
         episode_replays=results,blank_observation_kill_rates={k:v['kill_rate'] for k,v in blank.items()},
         wall_seconds=time.perf_counter()-start))
    print((out/'verification.json').read_text())

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--parent',required=True);p.add_argument('--repair',required=True);p.add_argument('--out',required=True)
    main(p.parse_args())
