"""Pre-lesion rehearsal, physically excluded lesions, and bounded replacement."""
from pathlib import Path
import argparse, itertools, json, time, resource, hashlib
import numpy as np
from core import Bank, Policy, digest
from doom import Environment, observe, evaluate, dump
from interfaces import QuadraticInterface


def snapshot_sources(out):
    import shutil
    d=out/'source';d.mkdir()
    for f in Path(__file__).parent.glob('*.py'):shutil.copy2(f,d/f.name)


def source_history(policy, scaler, count=2048):
    env=Environment(); rng=np.random.default_rng(44001); rows=[]; seed=400000
    image=env.reset(seed); start=time.perf_counter()
    while len(rows)<count:
        x=observe(image,scaler); rows.append(x)
        p,_=policy.forward(x)
        a=int(rng.integers(3)) if rng.random()<.5 else int(rng.choice(3,p=p[0]))
        image,_,done,_=env.step(a)
        if done:seed+=1;image=env.reset(seed)
    X=np.array(rows);s=np.tanh(X@policy.p['E']+policy.p['e'])
    h,j=policy.bank.features(s,policy.active,True)
    cost=dict(wall_seconds=time.perf_counter()-start,episodes=env.episodes,
              requested_tics=env.frames,observations=len(rows),seed_start=400000,seed_end=seed)
    env.close()
    return dict(X=X,s=s,h=h,j=j),cost


def fit_map(raw, jraw, target, jtarget, latent_scale, ridge):
    n,k=raw.shape;D=np.column_stack([raw,np.ones(n)])
    derivative=np.concatenate([jraw,np.zeros((n,1,9))],axis=1)
    # Both terms refer to the same affine map: fit value and partial contracts.
    J=(derivative*latent_scale[None,None,:]).transpose(0,2,1).reshape(-1,k+1)
    T=(jtarget*latent_scale[None,None,:]).transpose(0,2,1).reshape(-1,k)
    prior=np.vstack([np.eye(k),np.zeros((1,k))]); gram=D.T@D/n+.25*(J.T@J)/len(J)
    rhs=D.T@target/n+.25*(J.T@T)/len(J)
    P=np.linalg.solve(gram+ridge*np.eye(k+1),rhs+ridge*prior)
    return P[:k],P[k]


def profile_bank(bank,S,pool,out):
    start=time.perf_counter(); h,j=bank.features(S,pool,True)
    mu=S.mean(0);sd=np.maximum(S.std(0),.03);z=(S-mu)/sd
    nfit=1536
    profile=QuadraticInterface.fit(dict(z=z[:nfit],y=h[:nfit,:,None],
            g=(j[:nfit]*sd[None,None,:]).transpose(0,2,1)[:,:,:,None]),1.,True,1e-5)
    pred=profile.c[None]+z@profile.L.T+.5*np.einsum('ni,oij,nj->no',z,profile.H,z)
    pj=profile.L[None]+np.einsum('oij,nj->noi',profile.H,z)
    profile.save(out/'acquired-effect-interfaces.npz')
    np.savez_compressed(out/'surviving-source-responses.npz',ids=pool,h=h,j=j,mu=mu,sd=sd,
                        profile_values=pred,profile_partials=pj)
    diagnostic=dict(wall_seconds=time.perf_counter()-start,fit_points=nfit,check_points=len(S)-nfit,
                    value_check_rmse=float(np.sqrt(np.mean((h[nfit:]-pred[nfit:])**2))),
                    partial_check_rmse=float(np.sqrt(np.mean((j[nfit:]*sd[None,None,:]-pj[nfit:])**2))),
                    profile_array_bytes=profile.payload(),queried_pool_size=len(pool))
    return h,j,pred,pj,sd,diagnostic


def ranked_constructions(active,missing,pool,pred,pj,target,tj,sd,count=4):
    rankings={}; scores=np.zeros((len(missing),len(pool)))
    centered=pred-pred.mean(0)
    for row,slot in enumerate(missing):
        y=target[:,slot]; y0=y-y.mean();dy=tj[:,slot]*sd[None]
        numerator=np.mean(centered*y0[:,None],0)+.25*np.mean(pj*dy[:,None],axis=(0,2))
        denominator=np.mean(centered**2,0)+.25*np.mean(pj**2,axis=(0,2))
        a=numerator/np.maximum(denominator,1e-12);b=y.mean()-pred.mean(0)*a
        error=np.mean((pred*a[None]+b[None]-y[:,None])**2,0)
        error+=.25*np.mean((pj*a[None,:,None]-dy[:,None])**2,axis=(0,2))
        scores[row]=error
        rankings[str(slot)]=[dict(id=int(pool[i]),score=float(error[i])) for i in np.argsort(error)]
    beam=[(0.,[]) ]
    for row,slot in enumerate(missing):
        expanded=[]
        for score,ids in beam:
            for j in np.argsort(scores[row]):
                if int(pool[j]) not in ids:expanded.append((score+float(scores[row,j]),ids+[int(pool[j])]))
        beam=sorted(expanded,key=lambda x:(x[0],x[1]))[:count]
    results=[]
    for score,ids in beam:
        construction=active.copy()
        for slot,i in zip(missing,ids):construction[slot]=i
        results.append(dict(active=construction.tolist(),profile_score=score,ridge=1e-4))
    return results,rankings


def main(args):
    root=Path(args.parent);out=Path(args.out);out.mkdir(parents=True,exist_ok=False);snapshot_sources(out)
    start=time.perf_counter();full=Bank(dict(np.load(root/'bank.npz')))
    scaler=dict(np.load(root/'pixels.npz')); intact=Policy.load(root/'intact.npz',full)
    fixed_hash=digest(intact.p); data,histcost=source_history(intact,scaler)
    np.savez_compressed(out/'pre-lesion-history.npz',**data);dump(out/'history-cost.json',histcost)
    devseeds=list(range(310040,310080)); feedback=list(range(610000,610040))
    intactdev=evaluate(intact,scaler,devseeds);dump(out/'intact-development.json',intactdev)
    if intactdev['kill_rate']<.8:
        dump(out/'STOP.json',dict(reason='intact competence criterion not reached',development=intactdev));return
    lesions=[]; chosen=None
    for k in range(1,len(intact.active)+1):
        valid=[]
        for ids in itertools.combinations(map(int,intact.active),k):
            cut=full.without(set(ids));damaged=Policy.load(root/'intact.npz',cut);damaged.disabled=set(ids)
            result=evaluate(damaged,scaler,devseeds)
            record=dict(disabled=list(ids),**result);lesions.append(record)
            if result['kill_rate']<=.3 and intactdev['kill_rate']-result['kill_rate']>=.4:valid.append(record)
        if valid:
            chosen=min(valid,key=lambda r:(r['kill_rate'],r['mean_return'],r['disabled']));break
    dump(out/'lesion-development.json',lesions)
    if chosen is None:
        dump(out/'STOP.json',dict(reason='no development lesion satisfies predeclared criterion'));return
    forbidden=set(chosen['disabled']);survivors=full.without(forbidden)
    survivors.save(out/'surviving-bank.npz');damaged=Policy.load(root/'intact.npz',survivors)
    damaged.disabled=forbidden;damaged.save(out/'damaged.npz')
    missing=[i for i,v in enumerate(intact.active) if int(v) in forbidden]
    pool=np.array([int(i) for i in survivors.p['ids'] if int(i) not in intact.active])
    live=survivors.features(data['s'],[int(i) for i in intact.active if int(i) not in forbidden],True) if len(forbidden)<len(intact.active) else None
    h=np.zeros_like(data['h']);j=np.zeros_like(data['j'])
    slots=[i for i,v in enumerate(intact.active) if int(v) not in forbidden]
    if slots:h[:,slots]=live[0];j[:,slots]=live[1]
    nh,nj,pred,pj,sd,diagnostic=profile_bank(survivors,data['s'],pool,out)
    dump(out/'profile-diagnostics.json',diagnostic)
    guided,rankings=ranked_constructions(intact.active,missing,pool,pred,pj,data['h'],data['j'],sd)
    dump(out/'effect-rankings.json',rankings)
    rng=np.random.default_rng(78122);random=[]
    for _ in range(4):
        active=intact.active.copy();active[missing]=rng.choice(pool,len(missing),replace=False)
        random.append(dict(active=active.tolist(),ridge=1e-4))
    interface=[dict(active=intact.active.tolist(),ridge=r) for r in [1e-6,1e-4,1e-2,1.]]
    arms={};costs={}
    for arm,configs in [('interface-only',interface),('random-replacement',random),('guided-replacement',guided)]:
        begin=time.perf_counter();before=survivors.calls;beforej=survivors.partials;trials=[]
        folder=out/arm;folder.mkdir()
        for idx,config in enumerate(configs):
            policy=Policy.load(root/'intact.npz',survivors);policy.active=np.array(config['active']);policy.disabled=forbidden
            raw=h.copy();der=j.copy()
            if arm!='interface-only':
                for slot in missing:
                    ix=int(np.flatnonzero(pool==policy.active[slot])[0]);raw[:,slot]=nh[:,ix];der[:,slot]=nj[:,ix]
            policy.A,policy.offset=fit_map(raw,der,data['h'],data['j'],sd,config['ridge'])
            assert digest(policy.p)==fixed_hash
            result=evaluate(policy,scaler,feedback);policy.save(folder/f'candidate-{idx}.npz')
            row=dict(slot=idx,configuration=config,source_rmse=float(np.sqrt(np.mean((raw@policy.A+policy.offset-data['h'])**2))),**result)
            trials.append(row)
        selected=max(trials,key=lambda r:(r['kill_rate'],r['mean_return'],-r['slot']))
        arms[arm]=Policy.load(folder/f'candidate-{selected["slot"]}.npz',survivors)
        arms[arm].save(out/f'{arm}.npz');dump(folder/'feedback.json',trials);dump(folder/'selection.json',selected)
        costs[arm]=dict(wall_seconds=time.perf_counter()-begin,feedback_episodes=sum(len(r['episodes']) for r in trials),
             requested_tics=sum(r['frames'] for r in trials),native_responses=survivors.calls-before,native_partials=survivors.partials-beforej)
        print(json.dumps(dict(stage='repair-selected',arm=arm,selected=selected['slot'],kill_rate=selected['kill_rate'],mean_return=selected['mean_return'],disabled=sorted(forbidden),active=arms[arm].active.tolist())),flush=True)
    assert all(digest(p.p)==fixed_hash for p in arms.values())
    # All selections are sealed before the terminal game seeds are used.
    dump(out/'pre-test-seal.json',dict(disabled=sorted(forbidden),intact_active=intact.active.tolist(),
        frozen_adapter_and_action_readout_sha256=fixed_hash,surviving_bank_sha256=digest(survivors.p),
        artifacts={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in out.glob('*.npz')},
        terminal_seed_start=900000,terminal_episodes=100,
        note='Removed rows physically absent from damaged and repaired banks; pre-lesion cached targets are used.'))
    allpolicies={'intact':intact,'damaged':damaged,**arms};results={};testseeds=list(range(900000,900100))
    for name,policy in allpolicies.items():
        result=evaluate(policy,scaler,testseeds);results[name]=result;dump(out/f'test-{name}.json',result)
        print(json.dumps(dict(stage='heldout',arm=name,kill_rate=result['kill_rate'],mean_return=result['mean_return'])),flush=True)
    base=results['intact']['kill_rate'];cut=results['damaged']['kill_rate'];den=base-cut
    recovery={k:(v['kill_rate']-cut)/den if den>0 else None for k,v in results.items() if k not in ['intact','damaged']}
    guidedrate=results['guided-replacement']['kill_rate']
    assert digest(full.p)==full.seal and digest(survivors.p)==survivors.seal
    assert digest(intact.p)==fixed_hash and all(digest(p.p)==fixed_hash for p in arms.values())
    for name,policy in arms.items():
        assert len(set(policy.active))==len(intact.active)
        assert not forbidden.intersection(policy.active) if name!='interface-only' else True
    summary=dict(parent=str(root),disabled=sorted(forbidden),intact_active=intact.active.tolist(),
         recovery_fraction=recovery,primary_recovery_met=bool(den>0 and recovery['guided-replacement']>=.75 and guidedrate>cut),
         guided_beats_interface_only=bool(guidedrate>results['interface-only']['kill_rate']),
         guided_beats_random=bool(guidedrate>results['random-replacement']['kill_rate']),
         results={k:{j:v for j,v in r.items() if j!='episodes'} for k,r in results.items()},
         history_cost=histcost,profile_cost=diagnostic,repair_arm_costs=costs,
         all_fragment_parameters_unchanged=True,adapter_and_action_readout_unchanged=True,
         removed_fragments_physically_excluded=True,maximum_active_components=len(intact.active),
         original_archive_array_bytes=sum(v.nbytes for v in full.p.values()),
         surviving_archive_array_bytes=sum(v.nbytes for v in survivors.p.values()),
         source_history_array_bytes=sum(v.nbytes for v in data.values()),
         policy_parameter_bytes=sum(v.nbytes for v in intact.p.values()),
         wall_seconds=time.perf_counter()-start,peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
         caveat='Single seed, Basic scenario; no cross-seed generality or necessity of pretraining established. Requested frames bound terminal action truncation.')
    dump(out/'summary.json',summary)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--parent',required=True);p.add_argument('--out',required=True)
    main(p.parse_args())
