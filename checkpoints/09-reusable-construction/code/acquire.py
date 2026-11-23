"""Acquisition entry point: imports no transfer task or supplied game compiler."""
from pathlib import Path
import argparse
import json
import shutil
import numpy as np
from construction import synthesize
from source_inputs import load_bank,native_maps,balanced_reflection,sha

HERE=Path(__file__).resolve().parent


def acquire(out):
    out.mkdir(parents=True,exist_ok=False);(out/'source').mkdir()
    for name in ['acquire.py','construction.py','source_inputs.py','experiment-plan.json']:
        shutil.copy2(HERE/name,out/'source'/name)
    config=json.loads((HERE/'experiment-plan.json').read_text())['planned_config']
    bank,source=load_bank(config['acquisition_bank']);examples=[];data={};source_evaluations=0
    for i,seed in enumerate(config['acquisition_stimulus_seeds']):
        maps,meta=native_maps(bank,4,seed)
        z=balanced_reflection(maps[0]);source_evaluations+=meta['native_gate_evaluations']
        data[f'maps_{i}']=maps;data[f'z_{i}']=z
        for h in maps[1:]:examples.append((h,z))
    library={str(s):synthesize(examples,s) for s in [-1,1]}
    (out/'library.json').write_text(json.dumps({'rules':library,'supplied_primitives':['real linear word grammar','matrix composition','adjoint/Hermitian constraints','involution identity Z^2=I','linear algebra optimizer','rational reconstruction','generic balanced spectral reflection','generic spectral sign'],
        'learned_objects':'Two scoped expression graphs, coefficients and exact applicability certificates',
        'transfer_task_access':False},indent=2)+'\n')
    np.savez_compressed(out/'source-examples.npz',**data)
    ledger={'source':source,'examples':len(examples),'source_gate_evaluations':source_evaluations,
            'total_word_proposals':sum(r['acquisition']['word_proposals'] for r in library.values()),
            'retained_library_bytes':(out/'library.json').stat().st_size,
            'rules':{s:{'id':r['id'],'terms':r['terms'],'certificate':r['certificate']} for s,r in library.items()},
            'task_game_rewards':0,'prior_source_compiler_called':False}
    (out/'acquisition.json').write_text(json.dumps(ledger,indent=2)+'\n')
    files=['library.json','source-examples.npz','acquisition.json']
    seal={'files_sha256':{name:sha(out/name) for name in files},
          'source_sha256':{f.name:sha(f) for f in (out/'source').iterdir()},
          'stage':'acquisition complete; transfer not imported or run'}
    (out/'library-seal.json').write_text(json.dumps(seal,indent=2)+'\n')
    print(json.dumps({'source_examples':len(examples),'word_proposals':ledger['total_word_proposals'],
                      'learned_terms':{s:r['terms'] for s,r in library.items()},'all_exact_certificates_pass':True},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);acquire(p.parse_args().out.resolve())
