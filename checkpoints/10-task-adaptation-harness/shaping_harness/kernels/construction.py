"""Published Checkpoint 08 learning/construction kernels, made task-independent.

Continuous optimization is NumPy PPO; response/partial profiling and affine
transport propose component rebindings. Source coefficients stay frozen.
"""
import numpy as np
from .substrate import Bank, Adam, digest
from .effects import QuadraticInterface
from ..io import write_json as dump

class Construction:
    def __init__(self, bank, fixed, params, active):
        self.bank=bank; self.fixed={k:v.copy() for k,v in fixed.items()}
        self.p={k:v.copy() for k,v in params.items()};self.active=np.array(active,int)

    def forward(self, X, derivative=False):
        X=np.atleast_2d(X); z=(X@self.fixed['E']-self.fixed['zmean'])/self.fixed['zscale']
        s=np.tanh(z@self.p['R']+self.p['r'])
        result=self.bank.features(s,self.active,derivative)
        h=result[0] if derivative else result
        f=h@self.p['A']+self.p['o']; logits=f@self.fixed['W']+self.fixed['b']
        logits-=logits.max(1,keepdims=True);p=np.exp(logits);p/=p.sum(1,keepdims=True)
        v=f@self.p['c']+self.p['d'][0]
        return (p,v,(z,s,h,f,result[1])) if derivative else (p,v)

    def save(self,path):
        np.savez_compressed(path,**{f'fixed_{k}':v for k,v in self.fixed.items()},
                            **self.p,active=self.active)

    @classmethod
    def load(cls,path,bank):
        with np.load(path) as z:
            fixed={k[6:]:z[k] for k in z.files if k.startswith('fixed_')}
            p={k:z[k] for k in ['R','r','A','o','c','d']}
            return cls(bank,fixed,p,z['active'])

def gradients(policy,batch,ix):
    X,act,oldlog,advantages,returns=batch
    p,v,cache=policy.forward(X[ix],True);z,s,h,f,j=cache;n=len(ix)
    log=np.log(np.maximum(p[np.arange(n),act[ix]],1e-12))
    ratio=np.exp(np.clip(log-oldlog[ix],-20,20));adv=advantages[ix]
    moving=((adv>=0)&(ratio<=1.2))|((adv<0)&(ratio>=.8))
    one=np.zeros_like(p);one[np.arange(n),act[ix]]=1
    dl=(-(adv*ratio*moving)/n)[:,None]*(one-p)
    lp=np.log(np.maximum(p,1e-12))
    dl+=.01*p*(lp-(p*lp).sum(1,keepdims=True))/n
    dv=.5*(v-returns[ix])/n
    df=dl@policy.fixed['W'].T+dv[:,None]*policy.p['c']
    ds=np.einsum('nk,nkd->nd',df@policy.p['A'].T,j)*(1-s*s)
    grads=dict(R=z.T@ds,r=ds.sum(0),A=h.T@df,o=df.sum(0),c=f.T@dv,d=np.array([dv.sum()]))
    loss=float(-np.mean(np.minimum(ratio*adv,np.clip(ratio,.8,1.2)*adv))
               +.25*np.mean((v-returns[ix])**2)+.01*np.mean((p*lp).sum(1)))
    return grads,loss

def update(policy,batch,opt,rng,lr):
    X,act,old,adv,ret=batch;adv=(adv-adv.mean())/(adv.std()+1e-8)
    batch=(X,act,old,adv,ret);loss=[]
    for _ in range(6):
        for ix in np.array_split(rng.permutation(len(X)),max(1,len(X)//128)):
            g,l=gradients(policy,batch,ix);opt.step(policy.p,g,lr);loss.append(l)
    return float(np.mean(loss))

def propose(policy,batch,out,step):
    """Acquire a local response/partial description from current observations.

    All targets here describe AVAILABLE fragments at the current runtime state.
    There are no teacher actions, intact responses or successful-policy targets.
    """
    X,act,oldlog,adv,ret=batch;ix=np.linspace(0,len(X)-1,min(384,len(X)),dtype=int)
    p,v,cache=policy.forward(X[ix],True);z,s,h,f,j=cache
    ids=policy.bank.p['ids']; raw,jraw=policy.bank.features(s,ids,True)
    mu=s.mean(0);sd=np.maximum(s.std(0),.03);q=(s-mu)/sd
    nfit=min(256,len(ix)-64)
    profile=QuadraticInterface.fit(dict(z=q[:nfit],y=raw[:nfit,:,None],
       g=(jraw[:nfit]*sd[None,None,:]).transpose(0,2,1)[:,:,:,None]),1.,True,1e-4)
    pred=profile.c[None]+q@profile.L.T+.5*np.einsum('ni,oij,nj->no',q,profile.H,q)
    pj=profile.L[None]+np.einsum('oij,nj->noi',profile.H,q)
    profile.save(out/f'effects-{step:04d}.npz')
    aadv=adv[ix];aadv=(aadv-aadv.mean())/(aadv.std()+1e-8)
    one=np.zeros_like(p);one[np.arange(len(p)),act[ix]]=1
    dl=-(aadv[:,None]*(one-p))/len(p)
    dh=(dl@policy.fixed['W'].T)@policy.p['A'].T
    candidates=[]
    for slot in range(len(policy.active)):
        target=h[:,slot];tj=j[:,slot]*sd[None]
        for pos,cid in enumerate(ids):
            if int(cid) in policy.active:continue
            # Transport this slot's current response and local sensitivity.
            pc=pred[:,pos]-pred[:,pos].mean();tc=target-target.mean()
            scale=(np.mean(pc*tc)+.25*np.mean(pj[:,pos]*tj))/(np.mean(pc*pc)+.25*np.mean(pj[:,pos]**2)+1e-6)
            scale=float(np.clip(scale,-10,10));offset=float(target.mean()-pred[:,pos].mean()*scale)
            delta=pred[:,pos]*scale+offset-target
            # Policy-gradient alignment plus curvature of the softmax readout.
            direction=policy.p['A'][slot]@policy.fixed['W']
            dlog=delta[:,None]*direction
            curvature=.5*np.mean(np.sum(p*dlog*dlog,1)-np.sum(p*dlog,1)**2)
            score=float(np.sum(dh[:,slot]*delta)+.05*curvature)
            sensitivity=float(np.mean((pj[:,pos]*scale-tj)**2))
            candidates.append(dict(slot=slot,id=int(cid),scale=scale,offset=offset,
                                   score=score,partial_transport_error=sensitivity))
    candidates.sort(key=lambda t:(t['score'],t['partial_transport_error'],t['slot'],t['id']))
    dump(out/f'proposal-{step:04d}.json',dict(step=step,active=policy.active.tolist(),
        fit_points=nfit,check_points=len(ix)-nfit,
        response_check_rmse=float(np.sqrt(np.mean((pred[nfit:]-raw[nfit:])**2))),
        partial_check_rmse=float(np.sqrt(np.mean((pj[nfit:]-jraw[nfit:]*sd[None,None,:])**2))),
        candidates=candidates))
    return candidates[:3]

def rebind(policy,config):
    q=Construction(policy.bank,policy.fixed,policy.p,policy.active)
    slot=config['slot'];row=q.p['A'][slot].copy()
    q.active[slot]=config['id'];q.p['A'][slot]*=config['scale'];q.p['o']+=config['offset']*row
    return q
