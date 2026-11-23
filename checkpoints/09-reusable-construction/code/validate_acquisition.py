"""Validate learned rules in a supplied magic-square topology.

This portable backend directly controls source observables. It contains no
source-expression recipe: compile_goals obtains every projection from the
sealed acquired library. Projector probabilities independently check the circuit.
"""
from pathlib import Path
import argparse,json
import numpy as np
from construction import Constructor
from source_inputs import load_bank,native_maps,sha
from programs import compile_goals,magic_requirements,magic_square

HERE=Path(__file__).resolve().parent
H=np.array([[1,1],[1,-1]],complex)/np.sqrt(2)

def apply(state,matrix,wires):
    order=list(wires)+[i for i in range(8) if i not in wires]
    moved=state.reshape([2]*8).transpose(order)
    return (matrix@moved.reshape(2**len(wires),-1)).reshape([2]*8).transpose(np.argsort(order)).reshape(-1)

def transport_between(a,b):
    equations=np.concatenate([np.kron(np.eye(4),x)-np.kron(y.T,np.eye(4))
                              for x,y in zip(a['generators'],b['generators'])])
    _,singular,vt=np.linalg.svd(equations)
    left,sv,right=np.linalg.svd(vt[-1].reshape(4,4,order='F'))
    t=left@right
    error=max(float(np.max(abs(x@t-t@y))) for x,y in zip(a['generators'],b['generators']))
    assert error<1e-8
    return t,{'real_parameters':16,'calibration_equations':64,'intertwining_max_error':error,
              'orthogonality_error':float(np.max(abs(t.T@t-np.eye(4))))}

def bits(outcome):
    a0,a1,b0,b1=[(outcome>>(3-i))&1 for i in range(4)]
    return [a0,a1,a0^a1],[b0,b1,1^b0^b1]

def validate(acquisition,out):
    out.mkdir(parents=True,exist_ok=False)
    seal=json.loads((acquisition/'library-seal.json').read_text())
    for name,digest in seal['files_sha256'].items():assert sha(acquisition/name)==digest
    library=json.loads((acquisition/'library.json').read_text())['rules']
    config=json.loads((HERE/'experiment-plan.json').read_text())['planned_config']
    engine=Constructor(library);compiled=[];programs=[]
    for index,name in enumerate([config['acquisition_bank'],config['magic_validation_bob_bank']]):
        bank,source=load_bank(name)
        maps,_=native_maps(bank,4,config['acquisition_stimulus_seeds'][index])
        values,program=compile_goals(maps,magic_requirements(),engine)
        compiled.append({'generators':[values[k] for k in ['X1','Z1','X2','Z2']],
                         'square':magic_square(values)})
        programs.append({'source':source,'generated_program':program,'dimension':4})
    a,b=compiled;t,interface=transport_between(a,b)
    phi=np.zeros(16,complex)
    for i in range(4):phi[4*i+i]=.5
    shared=np.kron(np.eye(4),t.T)@phi
    records=[]
    for row in range(3):
        for col in range(3):
            state=np.kron(shared,np.eye(16)[0]);gate_count=0
            for party,context,square,data,ancillas in [('Alice',row,a['square'],[0,1],[4,5]),
                                                     ('Bob',col,b['square'],[2,3],[6,7])]:
                for k,anc in enumerate(ancillas):
                    observable=square[context,k] if party=='Alice' else square[k,context]
                    controlled=np.eye(8,dtype=complex);controlled[4:,4:]=observable
                    state=apply(state,H,[anc]);state=apply(state,controlled,[anc]+data)
                    state=apply(state,H,[anc]);gate_count+=3
            p=(abs(state.reshape(16,16))**2).sum(0);ref=[];valid=[]
            for outcome in range(16):
                aa,bb=bits(outcome)
                pa=(np.eye(4)+(-1)**aa[0]*a['square'][row,0])@(np.eye(4)+(-1)**aa[1]*a['square'][row,1])/4
                pb=(np.eye(4)+(-1)**bb[0]*b['square'][0,col])@(np.eye(4)+(-1)**bb[1]*b['square'][1,col])/4
                ref.append(float(np.vdot(shared,np.kron(pa,pb)@shared).real))
                valid.append(aa[col]==bb[row])
            error=float(np.max(abs(p-ref)));assert error<1e-8
            records.append({'row':row,'column':col,'exact_success':float(p[np.array(valid)].sum()),
                            'independent_probability_error':error,'local_gate_count':gate_count})
    result={'source_programs':programs,'rule_events':engine.events,
            'new_discoveries':sum(e['event']=='discover' for e in engine.events),'word_proposals':engine.proposals,
            'interface':interface,'records':records,'minimum_exact_success':min(r['exact_success'] for r in records),
            'backend':'Portable controlled-observable statevector with independent projector check',
            'complete_source_recipe_supplied':False}
    assert result['new_discoveries']==0 and result['minimum_exact_success']>1-1e-8
    (out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'magic_square_cases':len(records),'minimum_success':result['minimum_exact_success'],
                      'learned_rule_uses':len(engine.events)},indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--acquisition',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();validate(a.acquisition.resolve(),a.out.resolve())
