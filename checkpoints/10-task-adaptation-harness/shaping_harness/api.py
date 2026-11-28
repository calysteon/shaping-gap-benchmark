from dataclasses import dataclass,asdict,field
from typing import Any,Protocol,Callable
import numpy as np
from .io import fingerprint

@dataclass(frozen=True)
class TaskSpec:
    name:str
    observation_size:int
    actions:tuple[str,...]
    max_episode_steps:int
    reward_scale:float=1.
    version:str='1'
    parameters:dict=field(default_factory=dict)
    def __post_init__(self):
        if self.observation_size<1 or not self.actions or self.max_episode_steps<1 or self.reward_scale<=0:
            raise ValueError('Task specification needs a finite observation/action contract and positive limits')
    def payload(self):return asdict(self)
    @property
    def signature(self):return fingerprint(self.payload())

@dataclass
class Step:
    observation:np.ndarray|None
    reward:float
    terminated:bool
    success:bool=False
    ticks:int=1
    info:dict=field(default_factory=dict)

class TaskAdapter(Protocol):
    spec:TaskSpec
    def reset(self,seed:int)->np.ndarray:...
    def step(self,action:Any)->Step:...
    def close(self)->None:...

class Learner(Protocol):
    """A task supplies feedback; a compatible learner supplies acquisition."""
    def act(self,observation,explore,rng):...
    def update(self,batch,rng,learning_rate):...
    def proposals(self,batch,directory,update):...
    def save(self,path):...
    def clone(self):...
    def immutable_signature(self):...
    def signature(self):...
    def counters(self):...
    def restore_counters(self,values):...
    def state_bytes(self):...

def checked_observation(value,spec):
    array=np.asarray(value,dtype=np.float64)
    if array.shape!=(spec.observation_size,) or not np.isfinite(array).all():
        raise ValueError('Task observation violates declared finite vector shape')
    return array
