from pathlib import Path
import numpy as np
from .kernels.substrate import Bank,Adam,digest
from .kernels.construction import Construction,update,propose,rebind
from .io import write_npz,sha

ASSET=Path(__file__).resolve().parent/'assets/bank.npz'

class FrozenComponentLearner:
    """Published fragment/interface acquisition with a generic task boundary.

    PPO trains interface values. Source components, random observation projection
    and random action decoder remain fixed. This is learning, not weight-free
    computation or a claim that PPO itself is a new mechanism.
    """
    def __init__(self,bank,policy,scaler,optimizer=None):
        self.bank=bank;self.policy=policy;self.scaler={k:v.copy() for k,v in scaler.items()}
        self.optimizer=optimizer or Adam(self.policy.p)
    @classmethod
    def initialize(cls,observations,actions,seed):
        bank=Bank.from_file(ASSET);rng=np.random.default_rng(seed)
        mean=observations.mean(0);scale=np.maximum(observations.std(0),.02)
        X=np.clip((observations-mean)/scale,-5,5)/3
        E=rng.normal(size=(X.shape[1],9))/np.sqrt(X.shape[1]);z=X@E
        W=rng.normal(size=(4,actions))/2;W-=W.mean(1,keepdims=True)
        fixed={'E':E,'zmean':z.mean(0),'zscale':np.maximum(z.std(0),.01),'W':W,'b':np.zeros(actions)}
        _,j=bank.features(np.zeros((1,9)),bank.p['ids'],True);directions=j[0].copy();active=[]
        for _ in range(4):
            scores=np.sum(directions*directions,1);scores[active]=-1;index=int(np.argmax(scores));active.append(index)
            vector=directions[index]/max(np.linalg.norm(directions[index]),1e-12)
            directions-=np.outer(directions@vector,vector)
        params={'R':np.eye(9)*.15,'r':np.zeros(9),'A':np.eye(4),'o':np.zeros(4),'c':np.zeros(4),'d':np.zeros(1)}
        return cls(bank,Construction(bank,fixed,params,bank.p['ids'][active]),{'mean':mean,'scale':scale})
    def encode(self,observation):return np.clip((np.asarray(observation)-self.scaler['mean'])/self.scaler['scale'],-5,5)/3
    def act(self,observation,explore,rng):
        p,v=self.policy.forward(self.encode(observation));action=int(rng.choice(len(p[0]),p=p[0])) if explore else int(np.argmax(p[0]))
        return action,float(np.log(max(p[0,action],1e-12))),float(v[0])
    def update(self,batch,rng,learning_rate):
        X,actions,logs,advantages,returns=batch
        X=np.array([self.encode(x) for x in X])
        return update(self.policy,(X,np.asarray(actions,dtype=int),logs,advantages,returns),self.optimizer,rng,learning_rate)
    def proposals(self,batch,directory,update_number):
        X,actions,logs,advantages,returns=batch
        encoded=np.array([self.encode(x) for x in X])
        candidates=propose(self.policy,(encoded,np.asarray(actions,dtype=int),logs,advantages,returns),directory,update_number)
        answer=[]
        for configuration in candidates:
            answer.append((FrozenComponentLearner(self.bank,rebind(self.policy,configuration),self.scaler),configuration))
        return answer
    def clone(self):
        policy=Construction(self.bank,self.policy.fixed,self.policy.p,self.policy.active)
        opt=Adam(policy.p);opt.t=self.optimizer.t
        opt.m={k:v.copy() for k,v in self.optimizer.m.items()};opt.v={k:v.copy() for k,v in self.optimizer.v.items()}
        return FrozenComponentLearner(self.bank,policy,self.scaler,opt)
    def immutable_signature(self):return digest(self.bank.p)+':'+digest(self.policy.fixed)+':'+digest(self.scaler)
    def counters(self):return {'native_responses':self.bank.calls,'native_partial_entries':self.bank.partials}
    def restore_counters(self,values):
        self.bank.calls=values.get('native_responses',0);self.bank.partials=values.get('native_partial_entries',0)
    def state_bytes(self):
        return {'source_array_bytes':sum(v.nbytes for v in self.bank.p.values()),
                'fixed_array_bytes':sum(v.nbytes for v in self.policy.fixed.values())+sum(v.nbytes for v in self.scaler.values()),
                'acquired_array_bytes':sum(v.nbytes for v in self.policy.p.values())+self.policy.active.nbytes,
                'optimizer_array_bytes':sum(v.nbytes for v in self.optimizer.m.values())+sum(v.nbytes for v in self.optimizer.v.values()),
                'active_components':len(self.policy.active)}
    def signature(self):
        return digest({**self.policy.p,**{'fixed_'+k:v for k,v in self.policy.fixed.items()},
                      **{'scale_'+k:v for k,v in self.scaler.items()},'active':self.policy.active})
    def save(self,path):
        arrays={**self.policy.p,**{'fixed_'+k:v for k,v in self.policy.fixed.items()},
                **{'scale_'+k:v for k,v in self.scaler.items()},'active':self.policy.active,
                **{'adam_m_'+k:v for k,v in self.optimizer.m.items()},**{'adam_v_'+k:v for k,v in self.optimizer.v.items()},
                'adam_t':np.array(self.optimizer.t),'source_asset_sha256':np.array(sha(ASSET))}
        write_npz(path,arrays)
    @classmethod
    def load(cls,path,shared=None,bank=None):
        bank=bank or (shared.bank if shared is not None else Bank.from_file(ASSET))
        with np.load(path,allow_pickle=False) as f:
            if str(f['source_asset_sha256'])!=sha(ASSET):raise ValueError('Frozen source asset hash mismatch')
            arrays={k:f[k].copy() for k in f.files}
        fixed={k[6:]:v for k,v in arrays.items() if k.startswith('fixed_')}
        params={k:arrays[k] for k in ['R','r','A','o','c','d']}
        policy=Construction(bank,fixed,params,arrays['active']);opt=Adam(policy.p);opt.t=int(arrays['adam_t'])
        opt.m={k:arrays['adam_m_'+k] for k in params};opt.v={k:arrays['adam_v_'+k] for k in params}
        return cls(bank,policy,{k[6:]:v for k,v in arrays.items() if k.startswith('scale_')},opt)
