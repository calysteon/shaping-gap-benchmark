"""Pixels-only ViZDoom interface and reward-trained frozen-fragment controller."""
from pathlib import Path
import argparse, json, time, resource, hashlib, itertools
import numpy as np
import vizdoom as vzd
from core import Bank, Policy, Adam, ppo_update, digest

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent.parent/'05-component-learning-cycle/data/experiment/contexts/0.6B-151003-integrated/runtime.npz'

def dump(p,v): p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')

class Environment:
    def __init__(self, skip=4, visible=False):
        self.g=vzd.DoomGame(); self.g.load_config(str(Path(vzd.scenarios_path)/'basic.cfg'))
        self.g.set_window_visible(visible); self.g.set_sound_enabled(False)
        self.g.set_screen_resolution(vzd.ScreenResolution.RES_160X120)
        self.g.set_screen_format(vzd.ScreenFormat.RGB24)
        self.g.set_render_hud(False); self.g.set_render_weapon(False)
        self.g.set_render_crosshair(False); self.g.set_render_decals(False)
        self.g.set_render_particles(False); self.g.set_labels_buffer_enabled(False)
        self.g.set_objects_info_enabled(False); self.g.init()
        self.skip=skip; self.episodes=0; self.frames=0; self.steps=0
        self.actions=[[1,0,0],[0,1,0],[0,0,1]]

    def reset(self, seed):
        self.g.set_seed(int(seed)); self.g.new_episode(); self.episodes+=1
        self.total=0.; self.shots=0; self.elapsed=0; self.start_ammo=float(self.g.get_game_variable(vzd.GameVariable.AMMO2))
        return self.image()

    def image(self): return self.g.get_state().screen_buffer.copy()

    @staticmethod
    def pixels(image):
        return image.reshape(12,10,16,10,3).mean((1,3)).reshape(-1)/255.

    def step(self,a):
        r=float(self.g.make_action(self.actions[int(a)],self.skip)); done=self.g.is_episode_finished()
        # ViZDoom resets get_episode_time() to zero on a successful map exit.
        # Count requested repeat ticks consistently; terminal actions can finish early.
        self.frames+=self.skip; self.elapsed+=self.skip; self.steps+=1; self.total+=r
        ammo=float(self.g.get_game_variable(vzd.GameVariable.AMMO2)); self.shots=int(self.start_ammo-ammo)
        # Diagnostic only: game variables are never observations to the policy.
        killed=bool(self.g.get_game_variable(vzd.GameVariable.KILLCOUNT)>0)
        info=dict(return_=self.total,kill=killed,shots=self.shots,tics=self.elapsed)
        return None if done else self.image(),r,done,info

    def close(self): self.g.close()

def observe(image,scaler):
    return np.clip((Environment.pixels(image)-scaler['mean'])/scaler['scale'],-5,5)/3

def evaluate(policy,scaler,seeds,env=None,video=None):
    own=env is None; env=env or Environment(); rows=[]; frames=[]
    start=time.perf_counter(); before=env.frames
    for seed in seeds:
        image=env.reset(seed)
        while True:
            if video is not None: frames.append(image)
            p,_=policy.forward(observe(image,scaler)); a=int(np.argmax(p[0]))
            image,r,done,info=env.step(a)
            if done: rows.append(dict(seed=int(seed),**info)); break
    result=dict(episodes=rows,kill_rate=float(np.mean([r['kill'] for r in rows])),
                mean_return=float(np.mean([r['return_'] for r in rows])),
                mean_tics=float(np.mean([r['tics'] for r in rows])),
                mean_shots=float(np.mean([r['shots'] for r in rows])),
                frames=env.frames-before,wall_seconds=time.perf_counter()-start)
    if video is not None:
        import imageio.v2 as imageio
        imageio.mimsave(video,frames,fps=35/env.skip,macro_block_size=1)
    if own: env.close()
    return result

def main_train(args):
    out=Path(args.out); out.mkdir(parents=True,exist_ok=False)
    start=time.perf_counter(); rng=np.random.default_rng(args.seed); env=Environment()
    source=Path(args.bank)
    bank=Bank.from_file(source)
    bank.save(out/'bank.npz')
    # Unlabeled observation calibration; no object locations, game state or target labels.
    images=[]; image=env.reset(110000)
    for t in range(1024):
        images.append(Environment.pixels(image)); image,_,done,_=env.step(rng.integers(3))
        if done: image=env.reset(110001+env.episodes)
    images=np.array(images); scaler=dict(mean=images.mean(0),scale=np.maximum(images.std(0),.02))
    np.savez_compressed(out/'pixels.npz',**scaler)
    # Diverse native input-effect directions select the initial small active bank.
    _,j=bank.features(np.zeros((1,9)),bank.p['ids'],True)
    directions=j[0].copy(); active=[]
    for _ in range(args.active):
        score=np.sum(directions*directions,1); score[active]=-1; k=int(np.argmax(score)); active.append(k)
        v=directions[k]/max(np.linalg.norm(directions[k]),1e-12)
        directions-=np.outer(directions@v,v)
    policy=Policy(bank,active,args.seed); opt=Adam(policy.p)
    dump(out/'protocol.json',dict(seed=args.seed,active=active,updates=args.updates,batch=args.batch,
         source=str(source),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
         bank_sha256=bank.seal,training_seed_start=200000,development_seeds=[310000,310039],
         source_history_seed_start=400000,repair_feedback_seed_start=610000,heldout_seed_start=900000,
         observation='RGB block means, standardized without labels; no game variables',
         optimizer='NumPy PPO; train visual adapter and actor/value readouts, freeze native fragments',
         frame_accounting='Requested action-repeat tics, an upper bound when a terminal action finishes early',
         config=dict(gamma=.99,gae_lambda=.95,ppo_clip=.2,entropy=.01,lr=args.lr)))
    episode_seed=200000; image=env.reset(episode_seed); rows=[]; completed=[]; best=-1
    log=(out/'training.jsonl').open('x')
    for update in range(args.updates):
        X=[]; actions=[]; logs=[]; values=[]; rewards=[]; dones=[]
        for t in range(args.batch):
            x=observe(image,scaler); p,v=policy.forward(x); a=int(rng.choice(3,p=p[0]));
            X.append(x); actions.append(a); logs.append(np.log(max(p[0,a],1e-12))); values.append(v[0])
            image,r,done,info=env.step(a); rewards.append(r/100); dones.append(done)
            if done:
                completed.append(dict(seed=episode_seed,**info)); episode_seed+=1; image=env.reset(episode_seed)
        nextv=policy.forward(observe(image,scaler))[1][0]; adv=np.zeros(args.batch); running=0
        for t in reversed(range(args.batch)):
            nv=nextv if t==args.batch-1 else values[t+1]
            delta=rewards[t]+.99*nv*(not dones[t])-values[t]
            running=delta+.99*.95*(not dones[t])*running; adv[t]=running
        stats=ppo_update(policy,(np.array(X),np.array(actions),np.array(logs),adv,adv+np.array(values)),opt,rng,args.lr)
        recent=completed[-100:]
        row=dict(update=update+1,training_episodes=len(completed),frames=env.frames,
                 recent_kill_rate=float(np.mean([r['kill'] for r in recent])) if recent else 0,
                 recent_return=float(np.mean([r['return_'] for r in recent])) if recent else 0,
                 loss=stats,wall_seconds=time.perf_counter()-start)
        if (update+1)%args.assess==0 or update==args.updates-1:
            dev=evaluate(policy,scaler,range(310000,310040)); row['development']=dev
            key=dev['kill_rate']+dev['mean_return']*.0001
            if key>best: best=key; policy.save(out/'intact.npz'); dump(out/'best-development.json',row)
            print(json.dumps({k:v for k,v in row.items() if k!='development'} | {'development_kill_rate':dev['kill_rate'],'development_return':dev['mean_return']}),flush=True)
        elif (update+1)%5==0: print(json.dumps(row),flush=True)
        log.write(json.dumps(row)+'\n'); log.flush(); rows.append(row)
    policy.save(out/'last.npz'); log.close(); env.close()
    assert digest(bank.p)==bank.seal
    dump(out/'training-episodes.json',completed)
    dump(out/'training-summary.json',dict(wall_seconds=time.perf_counter()-start,frames=env.frames,
         native_responses=bank.calls,native_partials=bank.partials,peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
         original_bank_unchanged=True,active_components=active,best_score=best))

def check():
    source=HERE.parent/'assets/bank.npz' if (HERE.parent/'assets/bank.npz').exists() else SOURCE
    bank=Bank.from_file(source); rng=np.random.default_rng(418)
    s=rng.normal(size=(5,9))*.3; a,j=bank.features(s,[0,2,7],True)
    error=0
    for d in range(9):
        e=np.eye(9)[d]*1e-5
        fd=(bank.features(s+e,[0,2,7])-bank.features(s-e,[0,2,7]))/2e-5
        error=max(error,float(np.max(abs(fd-j[:,:,d]))))
    assert error<1e-7,(error,'partial check')
    cut=bank.without({0})
    try: cut.features(s,[0])
    except KeyError: pass
    else: raise AssertionError('removed fragment can execute')
    print(json.dumps(dict(analytic_partial_max_absolute_error=error,removed_fragment_execution_blocked=True)))

if __name__=='__main__':
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest='command',required=True)
    tr=sub.add_parser('train'); tr.add_argument('--out',required=True); tr.add_argument('--updates',type=int,default=100)
    tr.add_argument('--batch',type=int,default=1024); tr.add_argument('--seed',type=int,default=71)
    tr.add_argument('--active',type=int,default=4); tr.add_argument('--assess',type=int,default=10)
    tr.add_argument('--lr',type=float,default=.001)
    tr.add_argument('--bank',default=str(HERE.parent/'assets/bank.npz' if (HERE.parent/'assets/bank.npz').exists() else SOURCE))
    sub.add_parser('check')
    args=p.parse_args()
    check() if args.command=='check' else main_train(args)
