"""Run a sealed game controller on a seed chosen by the reader."""
from pathlib import Path
import argparse,json,time
import numpy as np
from core import Bank,Policy
from doom import Environment,observe

HERE=Path(__file__).resolve().parent

def main(args):
    assets=Path(args.assets)
    bankname='bank.npz' if args.controller=='intact' else 'surviving-bank.npz'
    if args.controller=='guided-replacement' and (assets/'deployed-bank.npz').exists():bankname='deployed-bank.npz'
    bank=Bank.from_file(assets/bankname)
    policy=Policy.load(assets/f'{args.controller}.npz',bank);scaler=dict(np.load(assets/'pixels.npz'))
    env=Environment(visible=not args.headless)
    frames=[];image=env.reset(args.seed)
    while True:
        if args.video:frames.append(image)
        p,_=policy.forward(observe(image,scaler));a=int(np.argmax(p[0]))
        image,r,done,info=env.step(a)
        if not args.headless:time.sleep(env.skip/35)
        if done:break
    env.close()
    if args.video:
        import imageio.v2 as imageio
        imageio.mimsave(args.video,frames,fps=35/env.skip,macro_block_size=1)
    print(json.dumps(dict(controller=args.controller,seed=args.seed,active=policy.active.tolist(),disabled=sorted(policy.disabled),**info),indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--controller',choices=['intact','damaged','interface-only','random-replacement','guided-replacement'],default='guided-replacement')
    p.add_argument('--assets',default=str(HERE.parent/'assets'));p.add_argument('--seed',type=int,default=900000)
    p.add_argument('--headless',action='store_true');p.add_argument('--video')
    main(p.parse_args())
