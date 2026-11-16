"""Pixels-only ViZDoom interface and reward-trained frozen-fragment controller."""
from pathlib import Path
import argparse, json, time, resource, hashlib, itertools
import numpy as np
import vizdoom as vzd
from substrate import Bank, digest

HERE=Path(__file__).resolve().parent
SOURCE=Path('/Users/calysteon/Documents/GitHub/shaping-gap-benchmark/checkpoints/05-component-learning-cycle/data/experiment/contexts/0.6B-151003-integrated/runtime.npz')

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

