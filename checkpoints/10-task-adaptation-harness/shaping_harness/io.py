from pathlib import Path
import hashlib,json,os,tempfile
import numpy as np

def action_payload(action):
    if isinstance(action,np.ndarray):
        return {'array':True,'shape':list(action.shape),'real':action.real.tolist(),
                'imag':action.imag.tolist() if np.iscomplexobj(action) else None}
    if isinstance(action,np.generic):return action.item()
    return action

def action_from_payload(value):
    if isinstance(value,dict) and value.get('array'):
        a=np.array(value['real'])
        if value['imag'] is not None:a=a+1j*np.array(value['imag'])
        return a.reshape(value['shape'])
    return value

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def fingerprint(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');os.replace(temporary,path)
def write_npz(path,arrays):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,suffix='.npz',delete=False) as handle:
        temporary=Path(handle.name);np.savez_compressed(handle,**arrays)
    os.replace(temporary,path)
def append_json(path,value):
    with Path(path).open('a') as handle:handle.write(json.dumps(value,allow_nan=False)+'\n')
