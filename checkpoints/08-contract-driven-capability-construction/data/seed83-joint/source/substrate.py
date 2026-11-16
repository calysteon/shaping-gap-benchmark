"""CPU-only frozen pretrained fragment controller; no text model execution."""
from pathlib import Path
import hashlib
import numpy as np


def digest(arrays):
    h = hashlib.sha256()
    for k, v in sorted(arrays.items()):
        a = np.ascontiguousarray(v)
        h.update(k.encode()); h.update(str(a.shape).encode()); h.update(a.tobytes())
    return h.hexdigest()


class Bank:
    def __init__(self, arrays):
        self.p = {k: np.array(v, copy=True) for k, v in arrays.items()}
        self.positions = {int(v): i for i, v in enumerate(self.p['ids'])}
        self.calls = 0; self.partials = 0
        self.seal = digest(self.p)

    @classmethod
    def from_file(cls, path):
        with np.load(path) as z:
            if 'ids' in z.files: return cls({k:z[k] for k in z.files})
        return cls.from_checkpoint(path)

    @classmethod
    def from_checkpoint(cls, path):
        with np.load(path) as z:
            V = z['V']
            p = dict(ids=np.arange(len(z['g0'])), G=z['G'] @ V,
                     U=z['Up'] @ V, g0=z['g0'], u0=z['u0'],
                     n0=z['norm0'], n1=V.T @ z['norm1'],
                     n2=V.T @ z['norm2'] @ V, eps=z['bank_eps'])
        b = cls(p)
        s = np.random.default_rng(1601).uniform(-.7, .7, (1024, 9))
        a = b.native(s, b.p['ids'])
        b.p['center'] = b.native(np.zeros((1, 9)), b.p['ids'])[0]
        b.p['scale'] = np.maximum(a.std(0), 1e-6)
        b.seal = digest(b.p)
        return b

    def without(self, forbidden):
        keep = np.array([i for i, v in enumerate(self.p['ids']) if int(v) not in forbidden])
        rows = {'ids', 'G', 'U', 'g0', 'u0', 'eps', 'center', 'scale'}
        return Bank({k: v[keep] if k in rows else v for k, v in self.p.items()})

    def native(self, s, ids, derivative=False):
        s = np.atleast_2d(s)
        ix = np.array([self.positions[int(v)] for v in ids])
        p = self.p
        r = np.sqrt(np.maximum(p['n0'] + 2 * (s @ p['n1'])[:, None]
                    + np.einsum('ni,ij,nj->n', s, p['n2'], s)[:, None]
                    + p['eps'][ix][None], 1e-20))
        g = (p['g0'][ix] + s @ p['G'][ix].T) / r
        u = (p['u0'][ix] + s @ p['U'][ix].T) / r
        sig = 1 / (1 + np.exp(np.clip(-g, -60, 60)))
        a = g * sig * u
        self.calls += a.size
        if not derivative: return a
        dr = (p['n1'][None, :] + s @ p['n2'])[:, None, :] / r[:, :, None]
        dg = (p['G'][ix][None] - g[:, :, None] * dr) / r[:, :, None]
        du = (p['U'][ix][None] - u[:, :, None] * dr) / r[:, :, None]
        da = ((sig + g * sig * (1 - sig)) * u)[:, :, None] * dg
        da += (g * sig)[:, :, None] * du
        self.partials += da.size
        return a, da

    def features(self, s, ids, derivative=False):
        ix = np.array([self.positions[int(v)] for v in ids])
        out = self.native(s, ids, derivative)
        a = out[0] if derivative else out
        h = np.tanh((a - self.p['center'][ix]) / self.p['scale'][ix])
        if derivative:
            return h, out[1] * ((1 - h*h) / self.p['scale'][ix])[:, :, None]
        return h

    def save(self, path): np.savez_compressed(path, **self.p)


class Policy:
    def __init__(self, bank, active, seed=71, params=None):
        self.bank = bank; self.active = np.array(active, int)
        k = len(active); rng = np.random.default_rng(seed)
        self.p = params or dict(E=rng.normal(size=(576, 9)) * .2 / np.sqrt(576),
                                e=np.zeros(9), W=rng.normal(size=(k, 3)) * .02,
                                b=np.zeros(3), V=np.zeros(k), v=np.zeros(1))
        self.A = np.eye(k); self.offset = np.zeros(k)
        self.disabled = set()

    def forward(self, X, derivative=False):
        X = np.atleast_2d(X)
        s = np.tanh(X @ self.p['E'] + self.p['e'])
        live = [int(i) for i in self.active if int(i) not in self.disabled]
        h = np.zeros((len(X), len(self.active)))
        dh = np.zeros((len(X), len(self.active), 9)) if derivative else None
        if live:
            out = self.bank.features(s, live, derivative)
            slots = [j for j, i in enumerate(self.active) if int(i) not in self.disabled]
            h[:, slots] = out[0] if derivative else out
            if derivative: dh[:, slots] = out[1]
        canonical = h @ self.A + self.offset
        logits = canonical @ self.p['W'] + self.p['b']
        logits -= logits.max(1, keepdims=True)
        probs = np.exp(logits); probs /= probs.sum(1, keepdims=True)
        value = canonical @ self.p['V'] + self.p['v'][0]
        if derivative: return probs, value, (X, s, h, canonical, dh)
        return probs, value

    def save(self, path):
        np.savez_compressed(path, **self.p, active=self.active, A=self.A,
                            offset=self.offset, disabled=np.array(sorted(self.disabled), int))

    @classmethod
    def load(cls, path, bank):
        with np.load(path) as z:
            obj = cls(bank, z['active'], params={k: z[k] for k in ['E','e','W','b','V','v']})
            obj.A=z['A']; obj.offset=z['offset']; obj.disabled=set(map(int,z['disabled']))
        return obj


class Adam:
    def __init__(self, params):
        self.m={k:np.zeros_like(v) for k,v in params.items()}
        self.v={k:np.zeros_like(v) for k,v in params.items()}; self.t=0

    def step(self, params, grads, lr):
        self.t += 1
        norm=np.sqrt(sum(np.sum(g*g) for g in grads.values()))
        clip=min(1., .7/max(norm,1e-12))
        for k,g in grads.items():
            g=g*clip
            self.m[k]=.9*self.m[k]+.1*g; self.v[k]=.999*self.v[k]+.001*g*g
            params[k] -= lr*(self.m[k]/(1-.9**self.t))/(np.sqrt(self.v[k]/(1-.999**self.t))+1e-8)


def ppo_update(policy, batch, optimizer, rng, lr=.001):
    X,act,oldlog,advantages,returns=batch
    advantages=(advantages-advantages.mean())/(advantages.std()+1e-8)
    metrics=[]
    for epoch in range(6):
        for ix in np.array_split(rng.permutation(len(X)), max(1,len(X)//128)):
            p,v,cache=policy.forward(X[ix],True); xx,s,h,f,j=cache; n=len(ix)
            log=np.log(np.maximum(p[np.arange(n),act[ix]],1e-12))
            ratio=np.exp(np.clip(log-oldlog[ix],-20,20)); adv=advantages[ix]
            unclipped=((adv>=0)&(ratio<=1.2))|((adv<0)&(ratio>=.8))
            coeff=-(adv*ratio*unclipped)/n
            one=np.zeros_like(p); one[np.arange(n),act[ix]]=1
            dl=coeff[:,None]*(one-p)
            lp=np.log(np.maximum(p,1e-12))
            dl+=.01*p*(lp-(p*lp).sum(1,keepdims=True))/n
            dv=.5*(v-returns[ix])/n
            df=dl@policy.p['W'].T+dv[:,None]*policy.p['V'][None]
            dh=df@policy.A.T
            ds=np.einsum('nk,nkd->nd',dh,j)*(1-s*s)
            grads=dict(W=f.T@dl,b=dl.sum(0),V=f.T@dv,v=np.array([dv.sum()]),E=xx.T@ds,e=ds.sum(0))
            optimizer.step(policy.p,grads,lr)
            metrics.append([float(np.mean((v-returns[ix])**2)),float(-np.mean((p*lp).sum(1)))])
    return np.mean(metrics,0).tolist()
