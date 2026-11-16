"""Contract-driven first acquisition over frozen fragments, without a teacher.

NumPy PPO is the conventional continuous optimizer. Acquired effect/partial
profiles propose discrete rebindings; an affine bridge transports the current
interface, and development feedback accepts or rolls back each proposal.
"""
from pathlib import Path
import argparse, hashlib, json, time, resource, shutil, copy
import numpy as np
from substrate import Bank, Adam, digest
from effects import QuadraticInterface
from environment import Environment, observe, evaluate, dump, SOURCE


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


def calibrate(bank,seed,out):
    rng=np.random.default_rng(seed);env=Environment();image=env.reset(810000);images=[]
    for _ in range(1024):
        images.append(Environment.pixels(image));image,_,done,_=env.step(rng.integers(3))
        if done:image=env.reset(810000+env.episodes)
    images=np.array(images);scaler=dict(mean=images.mean(0),scale=np.maximum(images.std(0),.02))
    X=np.clip((images-scaler['mean'])/scaler['scale'],-5,5)/3
    E=rng.normal(size=(576,9))/np.sqrt(576);z=X@E
    W=rng.normal(size=(4,3))/2;W-=W.mean(1,keepdims=True)
    fixed=dict(E=E,zmean=z.mean(0),zscale=np.maximum(z.std(0),.01),W=W,b=np.zeros(3))
    _,j=bank.features(np.zeros((1,9)),bank.p['ids'],True);directions=j[0].copy();active=[]
    for _ in range(4):
        scores=np.sum(directions*directions,1);scores[active]=-1;pos=int(np.argmax(scores));active.append(pos)
        vec=directions[pos]/max(np.linalg.norm(directions[pos]),1e-12);directions-=np.outer(directions@vec,vec)
    params=dict(R=np.eye(9)*.15,r=np.zeros(9),A=np.eye(4),o=np.zeros(4),c=np.zeros(4),d=np.zeros(1))
    policy=Construction(bank,fixed,params,bank.p['ids'][active])
    np.savez_compressed(out/'pixels.npz',**scaler);policy.save(out/'initial.npz')
    cost=dict(steps=env.steps,requested_tics=env.frames,episodes=env.episodes,
              observation_count=len(images),array_bytes=images.nbytes,
              note='Unlabeled random-action calibration; no competent controller or demonstrations.')
    env.close();return policy,scaler,cost


def train(args):
    out=Path(args.out);out.mkdir(parents=True,exist_ok=False);src=out/'source';src.mkdir()
    for path in Path(__file__).parent.glob('*.py'):shutil.copy2(path,src/path.name)
    start=time.perf_counter();bank=Bank.from_file(args.bank);bank.save(out/'bank.npz')
    policy,scaler,calibration=calibrate(bank,args.seed,out);fixed_hash=digest(policy.fixed)
    # Record the only external numerical input before any task learning.
    dump(out/'protocol.json',dict(seed=args.seed,arm=args.arm,updates=args.updates,batch=args.batch,lr=args.lr,
        assess=args.assess,topology_every=args.topology_every,bank_sha256=bank.seal,
        source_file_sha256=hashlib.sha256(Path(args.bank).read_bytes()).hexdigest(),
        allowed_external_inputs=[str(args.bank),'ViZDoom Basic config and game feedback'],
        no_intact_controller=True,no_teacher_targets=True,initial_controller_never_task_trained=True,
        fixed_hash=fixed_hash,active_cap=4,acquired_interface_parameters=110,critic_parameters=5,
        calibration=calibration,acquisition_seed_start=820000,development_seeds=[830000,830019],
        terminal_seeds=[980000,980099],success_criterion='>=80/100 terminal successes; report every seed/arm',
        fixed_arrays=list(policy.fixed),acquired_arrays=list(policy.p)))
    devseeds=list(range(830000,830020));initial=evaluate(policy,scaler,devseeds)
    dump(out/'initial-development.json',initial)
    rng=np.random.default_rng(args.seed+1000);opt=Adam(policy.p);env=Environment();seed=820000;image=env.reset(seed)
    completed=[];best=-float('inf');devcost=initial['frames'];devepisodes=len(devseeds);accepted=0;attempted=0
    log=(out/'training.jsonl').open('x')
    for step in range(1,args.updates+1):
        xs=[];actions=[];logs=[];vals=[];rewards=[];dones=[]
        for _ in range(args.batch):
            x=observe(image,scaler);p,v=policy.forward(x);a=int(rng.choice(3,p=p[0]))
            xs.append(x);actions.append(a);logs.append(np.log(max(p[0,a],1e-12)));vals.append(v[0])
            image,reward,done,info=env.step(a);rewards.append(reward/100);dones.append(done)
            if done:completed.append(dict(seed=seed,**info));seed+=1;image=env.reset(seed)
        nextv=policy.forward(observe(image,scaler))[1][0];adv=np.zeros(args.batch);running=0.
        for t in reversed(range(args.batch)):
            nv=nextv if t==args.batch-1 else vals[t+1]
            delta=rewards[t]+.99*nv*(not dones[t])-vals[t]
            running=delta+.99*.95*(not dones[t])*running;adv[t]=running
        batch=(np.array(xs),np.array(actions),np.array(logs),adv,adv+np.array(vals))
        loss=update(policy,batch,opt,rng,args.lr);row=dict(update=step,loss=loss,episodes=len(completed),
          acquisition_tics=env.frames,recent_kill_rate=float(np.mean([r['kill'] for r in completed[-100:]])) if completed else 0,
          active=policy.active.tolist(),wall_seconds=time.perf_counter()-start)
        if step%args.assess==0 or step==args.updates:
            dev=evaluate(policy,scaler,devseeds);devcost+=dev['frames'];devepisodes+=len(devseeds)
            if args.arm=='joint' and step%args.topology_every==0:
                proposals=propose(policy,batch,out,step);trials=[]
                for idx,config in enumerate(proposals):
                    candidate=rebind(policy,config);result=evaluate(candidate,scaler,devseeds)
                    devcost+=result['frames'];devepisodes+=len(devseeds);attempted+=1
                    candidate.save(out/f'candidate-{step:04d}-{idx}.npz')
                    trials.append(dict(configuration=config,result=result))
                ix=max(range(len(trials)),key=lambda i:(trials[i]['result']['kill_rate'],trials[i]['result']['mean_return'],-i))
                chosen=trials[ix];oldkey=(dev['kill_rate'],dev['mean_return']);newkey=(chosen['result']['kill_rate'],chosen['result']['mean_return'])
                accept=newkey>oldkey
                if accept:
                    policy=rebind(policy,chosen['configuration']);opt=Adam(policy.p);dev=chosen['result'];accepted+=1
                dump(out/f'selection-{step:04d}.json',dict(trials=trials,accepted=accept,selected=ix,
                     previous_score=oldkey,proposed_score=newkey,accepted_total=accepted))
            key=dev['kill_rate']+dev['mean_return']*.0001
            if key>best:
                best=key;policy.save(out/'retained.npz');dump(out/'best-development.json',dict(update=step,development=dev))
            row.update(development_kill_rate=dev['kill_rate'],development_return=dev['mean_return'],
                       accepted_rebindings=accepted,proposal_count=attempted)
            print(json.dumps(row),flush=True)
        log.write(json.dumps(row)+'\n');log.flush()
        assert digest(policy.fixed)==fixed_hash and digest(bank.p)==bank.seal
    log.close();policy.save(out/'last.npz');dump(out/'training-episodes.json',completed);env.close()
    # No terminal test in training. Seal retained artifact before a separate process evaluates.
    dump(out/'acquisition-seal.json',dict(bank_hash=bank.seal,fixed_hash=fixed_hash,
        retained_sha256=hashlib.sha256((out/'retained.npz').read_bytes()).hexdigest(),
        initial_sha256=hashlib.sha256((out/'initial.npz').read_bytes()).hexdigest(),
        terminal_seeds=[980000,980099],no_terminal_evaluation_yet=True))
    retained=Construction.load(out/'retained.npz',bank)
    dump(out/'cost.json',dict(wall_seconds=time.perf_counter()-start,calibration=calibration,
        acquisition_steps=env.steps,acquisition_requested_tics=env.frames,acquisition_completed_episodes=len(completed),
        development_requested_tics=devcost,development_episodes=devepisodes,proposals=attempted,accepted_rebindings=accepted,
        native_responses=bank.calls,native_partial_entries=bank.partials,source_array_bytes=sum(v.nbytes for v in bank.p.values()),
        fixed_interface_bytes=sum(v.nbytes for v in retained.fixed.values()),acquired_interface_bytes=sum(retained.p[k].nbytes for k in ['R','r','A','o']),
        training_critic_bytes=retained.p['c'].nbytes+retained.p['d'].nbytes,active_bindings_bytes=retained.active.nbytes,
        process_peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        rss_scope='Python process RUSAGE_SELF; separate game engine excluded; platform units recorded in environment.',
        best_development_score=best,source_and_fixed_hashes_unchanged=True))


def test(args):
    root=Path(args.run);out=root/'terminal.json'
    if out.exists():raise FileExistsError('Terminal outcomes already exist; use replay command for independent replay.')
    seal=json.loads((root/'acquisition-seal.json').read_text())
    assert hashlib.sha256((root/'retained.npz').read_bytes()).hexdigest()==seal['retained_sha256']
    bank=Bank.from_file(root/'bank.npz');scaler=dict(np.load(root/'pixels.npz'))
    initial=Construction.load(root/'initial.npz',bank);retained=Construction.load(root/'retained.npz',bank)
    assert digest(initial.fixed)==digest(retained.fixed)==seal['fixed_hash'];assert bank.seal==seal['bank_hash']
    seeds=list(range(980000,980100));result={}
    for name,policy in [('initial',initial),('retained',retained)]:
        result[name]=evaluate(policy,scaler,seeds)
        print(json.dumps(dict(arm=name,kill_rate=result[name]['kill_rate'],mean_return=result[name]['mean_return'])),flush=True)
    dump(out,dict(results=result,criterion_met=result['retained']['kill_rate']>=.8,
         initial_failure_criterion_met=result['initial']['kill_rate']<=.3,
         seal_sha256=hashlib.sha256((root/'acquisition-seal.json').read_bytes()).hexdigest()))


def check():
    bank=Bank.from_file(SOURCE);rng=np.random.default_rng(9)
    fixed=dict(E=rng.normal(size=(576,9))*.1,zmean=np.zeros(9),zscale=np.ones(9),
               W=rng.normal(size=(4,3)),b=np.zeros(3))
    p=dict(R=rng.normal(size=(9,9))*.02,r=np.zeros(9),A=np.eye(4),o=np.zeros(4),c=rng.normal(size=4)*.1,d=np.zeros(1))
    policy=Construction(bank,fixed,p,[12,5,11,17]);X=rng.normal(size=(7,576))*.1
    prob,v=policy.forward(X);act=np.arange(7)%3;logs=np.log(prob[np.arange(7),act])
    batch=(X,act,logs,rng.normal(size=7),rng.normal(size=7));grads,loss=gradients(policy,batch,np.arange(7));errors={}
    for key in p:
        error=0.
        for idx in list(np.ndindex(policy.p[key].shape))[:20]:
            val=policy.p[key][idx];policy.p[key][idx]=val+1e-5;up=gradients(policy,batch,np.arange(7))[1]
            policy.p[key][idx]=val-1e-5;down=gradients(policy,batch,np.arange(7))[1];policy.p[key][idx]=val
            error=max(error,abs((up-down)/2e-5-grads[key][idx]))
        errors[key]=error
    assert max(errors.values())<1e-6,errors
    print(json.dumps(dict(gradient_max_absolute_errors=errors,passed=True)))


if __name__=='__main__':
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='command',required=True)
    t=sub.add_parser('train');t.add_argument('--out',required=True);t.add_argument('--bank',default=str(SOURCE))
    t.add_argument('--seed',type=int,default=81);t.add_argument('--arm',choices=['joint','interface'],default='joint')
    t.add_argument('--updates',type=int,default=160);t.add_argument('--batch',type=int,default=1024)
    t.add_argument('--assess',type=int,default=10);t.add_argument('--topology-every',type=int,default=20)
    t.add_argument('--lr',type=float,default=.003)
    t=sub.add_parser('test');t.add_argument('--run',required=True);sub.add_parser('check')
    a=p.parse_args();{'train':train,'test':test,'check':lambda _:check()}[a.command](a)
