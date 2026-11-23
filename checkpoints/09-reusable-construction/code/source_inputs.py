"""Only native source relations and disclosed functional-calculus primitives."""
from pathlib import Path
import hashlib
import json
import numpy as np

ROOT=Path(__file__).resolve().parent.parent
BANKS=ROOT/'assets'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_bank(name):
    records=json.loads((BANKS/'manifest.json').read_text())['records']
    record=next(r for r in records if r['file']==name+'.npz')
    path=BANKS/record['file'];assert sha(path)==record['sha256']
    with np.load(path) as z:bank={k:z[k].copy() for k in z.files}
    return bank,{'name':name,'file_sha256':sha(path),'asset_file':record['file'],
                 'original_parameter_digest':record['parameter_sha256']}


def native_maps(bank,dimension,seed,count=4):
    g,u,d=(bank[k].astype(float) for k in ['G','U','D'])
    if np.linalg.matrix_rank(d[:dimension].T)<dimension:raise ValueError('Insufficient source port rank')
    port,r=np.linalg.qr(d[:dimension].T)
    port*=np.where(np.diag(r)<0,-1.,1.)[None]
    rng=np.random.default_rng(seed);maps=[];stimuli=[]
    for scale in [.12,.25,.5,.8][:count]:
        x=rng.normal(size=g.shape[1])*scale;stimuli.append(x)
        rho=np.sqrt(np.mean(x*x)+bank['eps']);raw=g@x/rho
        gate=raw*np.exp(-np.logaddexp(0,-raw))
        value=(d@port).T@((gate/rho)[:,None]*(u@port))
        maps.append((value+value.T)/2)
    return np.array(maps),{'dimension':dimension,'source_contexts':count,'native_gate_evaluations':count*len(g),
                          'port_orthogonality_error':float(np.max(abs(port.T@port-np.eye(dimension)))),
                          'seed':seed,'port':port,'stimuli':np.array(stimuli)}


def balanced_reflection(h):
    values,vectors=np.linalg.eigh((h+h.T)/2);n=len(h)
    threshold=(values[n//2-1]+values[n//2])/2
    if values[n//2]-values[n//2-1]<1e-12:raise ValueError('Source spectral partition is degenerate')
    return (vectors*np.where(values>threshold,1.,-1.))@vectors.T


def sign(h):
    values,vectors=np.linalg.eigh((h+h.conj().T)/2)
    if min(abs(values))<1e-12:raise ValueError('Source sign is degenerate')
    return (vectors*np.sign(values))@vectors.conj().T
