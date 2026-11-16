"""Run retained or initial construction from a clean process; no optimization."""
from pathlib import Path
import argparse,json,time
import numpy as np
from construct import Construction
from substrate import Bank
from environment import Environment,observe

def main(a):
    # Artifact layout code/play.py beside ../data; local engineering uses runs/.
    here=Path(__file__).resolve().parent
    data=here.parent/'data'
    if data.is_dir():folder=data/f'seed{a.controller_seed}-{a.arm}'
    else:folder=here/'runs'/('pilot-v1-seed81' if (a.controller_seed,a.arm)==(81,'joint') else f'v1-seed{a.controller_seed}-{a.arm}')
    bank=Bank.from_file(folder/'bank.npz');scaler=dict(np.load(folder/'pixels.npz'))
    policy=Construction.load(folder/('initial.npz' if a.initial else 'retained.npz'),bank)
    env=Environment(visible=not a.headless);image=env.reset(a.game_seed)
    while True:
        p,_=policy.forward(observe(image,scaler));image,_,done,info=env.step(np.argmax(p[0]))
        if not a.headless:time.sleep(4/35)
        if done:break
    env.close();print(json.dumps(dict(controller_seed=a.controller_seed,arm=a.arm,initial=a.initial,game_seed=a.game_seed,**info)))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--controller-seed',type=int,choices=[81,82,83],default=81)
    p.add_argument('--arm',choices=['joint','interface'],default='joint');p.add_argument('--game-seed',type=int,default=980000)
    p.add_argument('--initial',action='store_true');p.add_argument('--headless',action='store_true');main(p.parse_args())
