import numpy as np
from .api import TaskSpec,Step

class DoomBasicTask:
    """Optional ViZDoom adapter: only screen pixels are policy observations."""
    def __init__(self,visible=False):
        from pathlib import Path
        import vizdoom as vzd
        self.vzd=vzd;self.game=vzd.DoomGame();self.game.load_config(str(Path(vzd.scenarios_path)/'basic.cfg'))
        self.game.set_window_visible(visible);self.game.set_sound_enabled(False)
        self.game.set_screen_resolution(vzd.ScreenResolution.RES_160X120)
        self.game.set_screen_format(vzd.ScreenFormat.RGB24)
        for name in ['hud','weapon','crosshair','decals','particles']:getattr(self.game,'set_render_'+name)(False)
        self.game.set_labels_buffer_enabled(False);self.game.set_objects_info_enabled(False);self.game.init()
        self.skip=4;self.actions=[[1,0,0],[0,1,0],[0,0,1]]
        self.spec=TaskSpec('vizdoom-basic',576,('left','right','fire'),256,100.,parameters={'scenario':'basic','ticks_per_action':4,'pixels':'12x16 RGB block means'})
    def observe(self):
        image=self.game.get_state().screen_buffer
        return image.reshape(12,10,16,10,3).mean((1,3)).reshape(-1)/255.
    def reset(self,seed):
        self.game.set_seed(int(seed));self.game.new_episode();self.elapsed=0;return self.observe()
    def step(self,action):
        reward=float(self.game.make_action(self.actions[int(action)],self.skip));self.elapsed+=self.skip
        done=self.game.is_episode_finished()
        success=bool(self.game.get_game_variable(self.vzd.GameVariable.KILLCOUNT)>0)
        return Step(None if done else self.observe(),reward,done,success,self.skip,
                    {'requested_ticks':self.elapsed})
    def close(self):self.game.close()

class LineReachTask:
    """Fast numeric-control adapter for API/resume checks, not a novelty benchmark."""
    def __init__(self):
        self.spec=TaskSpec('line-reach',3,('left','hold','right'),40,1.,parameters={'reach_distance':.08})
    def reset(self,seed):
        self.rng=np.random.default_rng(seed);self.position=float(self.rng.uniform(-1.,1.))
        self.target=float(self.rng.choice([-0.85,.85]));self.velocity=0.;self.steps=0
        return self.observe()
    def observe(self):return np.array([self.position,self.velocity,self.target])
    def step(self,action):
        previous=abs(self.position-self.target);self.velocity=.5*self.velocity+.06*(int(action)-1)
        self.position=float(np.clip(self.position+self.velocity,-1.2,1.2));self.steps+=1
        distance=abs(self.position-self.target);success=distance<.08
        reward=previous-distance-.005+(1. if success else 0.)
        done=success or self.steps>=40
        return Step(None if done else self.observe(),reward,done,success)
    def close(self):pass

TASKS={'doom':DoomBasicTask,'line-reach':LineReachTask}
def task_factory(name):
    if name in TASKS:return TASKS[name]
    if name in ['operators','operators-8']:
        from .operator_task import InterferenceTask,Interference8Task
        return InterferenceTask if name=='operators' else Interference8Task
    import importlib
    module,attribute=name.split(':',1)
    return getattr(importlib.import_module(module),attribute)
