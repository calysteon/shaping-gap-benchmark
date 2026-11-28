import numpy as np
from .api import TaskSpec,Step
from .kernels.operator_source import instance,oracle,MANIFEST
from .io import fingerprint

def pack(h,contexts):
    return np.concatenate([part.reshape(-1) for a in [h,*contexts] for part in [a.real,a.imag]])

def unpack(observation):
    n=int(round(np.sqrt(len(observation)/6)))
    if 6*n*n!=len(observation):raise ValueError('Malformed operator task observation')
    pieces=np.asarray(observation).reshape(6,n,n)
    return pieces[0]+1j*pieces[1],[pieces[2]+1j*pieces[3],pieces[4]+1j*pieces[5]]

class InterferenceTask:
    """A one-step solution task; the harness learns from successive task jobs.

    Task specification supplies closest joint commutation as the contract.
    Only the environment evaluates against the dense oracle. The constructor
    learner receives matrices and requirement feedback, never latent angles.
    """
    def __init__(self,dimension=4):
        self.dimension=dimension
        self.spec=TaskSpec('interfering-source-operators',6*dimension*dimension,('submit-operator',),1,1.,
           parameters={'dimension':dimension,'action':'complex matrix','contract':'closest Hermitian operator commuting with both contexts',
                       'tolerance':1e-8,'source_pool':fingerprint([r['sha256'] for r in MANIFEST['records']]),
                       'tick_unit':'materialized native source gate evaluations'})
    def reset(self,seed):
        rng=np.random.default_rng(seed);choices=[b for b in [1,2,4] if self.dimension%(2*b)==0]
        blocks=int(rng.choice(choices))
        if blocks==1:angles=[float(rng.uniform(.15,1.35))]
        elif blocks==2:angles=[float(rng.uniform(.15,.6)),float(rng.uniform(.85,1.35))]
        else:angles=np.linspace(.18,1.35,blocks)+rng.uniform(-.03,.03,blocks)
        receipt=MANIFEST['records'][int(rng.integers(len(MANIFEST['records'])))];name=receipt['file'][:-4]
        self.h,self.contexts,_,_=instance(name,angles,self.dimension//(2*blocks),int(seed))
        self.target,_=oracle(self.h,self.contexts)
        return pack(self.h,self.contexts)
    def sample_action(self,rng):return np.zeros((self.dimension,self.dimension),complex)
    def step(self,action):
        value=np.asarray(action)
        if value.shape!=self.h.shape or not np.isfinite(value).all():raise ValueError('Task requires a finite operator matrix')
        error=float(np.linalg.norm(value-self.target))
        residual=max(float(np.linalg.norm(z@value-value@z)) for z in self.contexts)
        success=max(error,residual,float(np.linalg.norm(value-value.conj().T)))<1e-8
        return Step(None,-error,True,success,48,{'oracle_error':error,'relation_residual':residual})
    def close(self):pass

class Interference8Task(InterferenceTask):
    def __init__(self):super().__init__(8)
