from pathlib import Path
import hashlib,json
import numpy as np

ASSETS=Path(__file__).resolve().parent.parent/'assets/operators'
MANIFEST=json.loads((ASSETS/'manifest.json').read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def instance(name,angles,copies,seed):
    receipt=next(r for r in MANIFEST['records'] if r['file']==name+'.npz')
    assert sha(ASSETS/receipt['file'])==receipt['sha256']
    with np.load(ASSETS/receipt['file'],allow_pickle=False) as z:bank={k:z[k].copy() for k in z.files}
    n=2*len(angles)*copies;g,u,d=[bank[k].astype(float) for k in ['G','U','D']]
    q,r=np.linalg.qr(d[:n].T);assert q.shape[1]==n
    q*=np.where(np.diag(r)<0,-1.,1.)[None]
    rng=np.random.default_rng(seed);maps=[];stimuli=[]
    for scale in [.12,.25]:
        x=rng.normal(size=g.shape[1])*scale;stimuli.append(x)
        rho=np.sqrt(np.mean(x*x)+bank['eps']);a=g@x/rho
        gate=a*np.exp(-np.logaddexp(0,-a))
        raw=(d@q).T@((gate/rho)[:,None]*(u@q))
        maps.append((raw+raw.T)/2+1j*(raw-raw.T)/2)
    _,encoding=np.linalg.eigh(maps[0])
    z0=np.diag([1.,-1.]);x0=np.array([[0.,1.],[1.,0.]])
    z=np.zeros((n,n));w=np.zeros((n,n))
    width=2*copies
    for j,angle in enumerate(angles):
        block=slice(j*width,(j+1)*width)
        z[block,block]=np.kron(z0,np.eye(copies))
        w[block,block]=np.kron(np.cos(angle)*z0+np.sin(angle)*x0,np.eye(copies))
    contexts=[encoding@v@encoding.conj().T for v in [z,w]]
    scale=float(np.linalg.norm(maps[1]));h=maps[1]/scale
    geometry={'port':q,'stimuli':np.array(stimuli),'maps':np.array(maps),'encoding':encoding,
              'contexts':np.array(contexts),'h':h,'normalization':np.array(scale),'angles':np.array(angles)}
    meta={'bank':name,'source_sha256':receipt['sha256'],'seed':seed,'dimension':n,'blocks':len(angles),
          'copies':copies,'angles':list(map(float,angles)),'native_source_gate_evaluations':48,
          'fixture_scope':'Supplied rotated block involutions; source coefficients fixed; latent angle metadata is not passed to learner'}
    return h,contexts,meta,geometry

def oracle(h,contexts):
    n=len(h);loss=sum((np.eye(n*n)-np.kron(z.T,z))/2 for z in contexts)
    values,vectors=np.linalg.eigh((loss+loss.conj().T)/2)
    kernel=vectors[:,values<1e-9];v=h.reshape(-1,order='F')
    out=(kernel@(kernel.conj().T@v)).reshape(h.shape,order='F')
    return out,{'kernel_dimension':kernel.shape[1],'minimum_positive_loss_eigenvalue':float(values[values>=1e-9].min())}
