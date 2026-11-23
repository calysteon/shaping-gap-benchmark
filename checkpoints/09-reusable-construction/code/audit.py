"""Independent mathematical certificates, source reconstruction and circuit replay."""
from pathlib import Path
import argparse
import ast
import json
from fractions import Fraction
import numpy as np
from source_inputs import sha,load_bank
from construction import certify


def restore(v):return np.array(v['real'])+1j*np.array(v['imag'])


def dense_gate(matrix,wires):
    # Independently form its complete six-qubit matrix by basis-index embedding.
    size=64;full=np.zeros((size,size),complex)
    for column in range(size):
        input_local=0
        for wire in wires:input_local=(input_local<<1)|((column>>(5-wire))&1)
        cleared=column
        for wire in wires:cleared&=~(1<<(5-wire))
        for output_local in range(2**len(wires)):
            row=cleared
            for k,wire in enumerate(wires):row|=((output_local>>(len(wires)-1-k))&1)<<(5-wire)
            full[row,column]=matrix[output_local,input_local]
    return full


def independent_superoperator(rule,z):
    n=len(z);superop=np.zeros((n*n,n*n),complex)
    for term in rule['terms']:
        word=term['word'];at=word.index('H');left=np.eye(n,dtype=complex);right=np.eye(n,dtype=complex)
        for _ in word[:at]:left=left@z
        for _ in word[at+1:]:right=right@z
        superop+=float(Fraction(*term['coefficient']))*np.kron(right.T,left)
    return superop


def audit(acquisition,transfer):
    library=json.loads((acquisition/'library.json').read_text())['rules']
    seal=json.loads((acquisition/'library-seal.json').read_text())
    for name,digest in seal['files_sha256'].items():assert sha(acquisition/name)==digest
    for name,digest in seal['source_sha256'].items():assert sha(acquisition/'source'/name)==digest
    runseal=json.loads((transfer/'run-seal.json').read_text())
    for name,digest in runseal['files_sha256'].items():assert sha(transfer/name)==digest
    # The acquisition entry point has no imports of a task-specific compiler/reference.
    tree=ast.parse((acquisition/'source/acquire.py').read_text())
    imports=[n.module for n in ast.walk(tree) if isinstance(n,ast.ImportFrom)]
    assert not any('ghz' in str(m) or 'source_algebra' in str(m) or 'programs' in str(m) for m in imports)
    rng=np.random.default_rng(2311083);proof_errors=[]
    for rule in library.values():
        certify(rule)
        for n in [3,4,7]:
            raw=rng.normal(size=(n,n))+1j*rng.normal(size=(n,n));q,_=np.linalg.qr(raw)
            signature=np.ones(n);signature[:n//2]=-1
            z=(q*signature)@q.conj().T;superop=independent_superoperator(rule,z)
            proof_errors += [float(np.max(abs(superop@superop-superop))),float(np.max(abs(superop-superop.conj().T)))]
            target=np.kron(np.eye(n),z)-rule['relation_sign']*np.kron(z.T,np.eye(n))
            proof_errors.append(float(np.max(abs(target@superop))))
    invalid=json.loads(json.dumps(library['-1']));invalid['terms'][0]['coefficient']=[1,1]
    rejected=False
    try:certify(invalid)
    except ValueError:rejected=True
    assert rejected and max(proof_errors)<1e-10
    results=json.loads((transfer/'results.json').read_text())
    provenance=json.loads((transfer/'source-provenance.json').read_text())
    geometry=np.load(transfer/'source-geometry.npz')
    source_errors=[]
    for record in provenance:
        bank,identity=load_bank(record['source']['name'])
        assert identity['file_sha256']==record['source']['file_sha256']
        prefix=f"t{record['trial']}_p{record['party']}_"
        port=geometry[prefix+'port'];stimuli=geometry[prefix+'stimuli'];stored=geometry[prefix+'maps']
        for index,x in enumerate(stimuli):
            value=np.zeros((2,2))
            for j in range(len(bank['G'])):
                g=bank['G'][j].astype(float);u=bank['U'][j].astype(float);d=bank['D'][j].astype(float)
                rho=np.sqrt(np.mean(x*x)+bank['eps'][j]);gate=g@x/rho
                silu=gate*np.exp(-np.logaddexp(0,-gate))
                value+=silu/rho*np.outer(port.T@d,u@port)
            source_errors.append(float(np.max(abs((value+value.T)/2-stored[index]))))
    gate_count=0;errors=[];local_checks=0;cache={}
    for record in results['records']:
        signatures=[{}, {}, {}]
        for case in record['cases']:
            trace=json.loads((transfer/'traces'/case['trace']).read_text())
            state=np.zeros(64,complex);state[0]=1;post=False;local=[[],[],[]]
            for event in trace['events']:
                if event.get('event')=='input_boundary':post=True;continue
                if 'matrix' not in event:continue
                if post:
                    party=int(event['owner'][-1]);assert set(event['wires'])<={party,party+3}
                    local[party].append({k:v for k,v in event.items() if k not in ['stage','owner']})
                key=json.dumps({'matrix':event['matrix'],'wires':event['wires']},sort_keys=True)
                if key not in cache:cache[key]=dense_gate(restore(event['matrix']),event['wires'])
                state=cache[key]@state;gate_count+=1
            p=(abs(state.reshape(8,8))**2).sum(0)
            errors.append(float(np.max(abs(p-np.array(trace['final_probabilities'])))))
            for party,bit in enumerate(case['inputs']):
                if bit in signatures[party]:assert signatures[party][bit]==local[party]
                signatures[party][bit]=local[party];local_checks+=1
            mask=np.array([i.bit_count()%2==(sum(case['inputs'])//2)%2 for i in range(8)])
            assert int(np.array(trace['sample_counts'])[mask].sum())==case['sampled_wins']
        for program in record['source_programs']:
            node=program['generated_program'][1]['program']['input']
            assert node['operation']=='acquired_rule' and node['relation_sign']==-1
            if record['variant']=='retained':assert node['rule_id']==library['-1']['id']
    assert max(errors)<1e-10 and max(source_errors)<1e-8
    answer={'passed':True,'sealed_library_verified':True,'acquisition_task_imports':imports,
            'acquisition_imports_transfer_task':False,'exact_certificates_verified':2,
            'independent_superoperator_dimensions':[3,4,7],'maximum_superoperator_certificate_error':max(proof_errors),
            'invalid_rule_certificate_rejected':rejected,'source_port_contexts_reconstructed':len(source_errors),
            'maximum_literal_source_map_error':max(source_errors),'programs_replayed':len(results['records']),
            'quantum_input_cases_replayed':sum(len(r['cases']) for r in results['records']),
            'gate_instances_replayed':gate_count,'maximum_probability_replay_error':max(errors),
            'local_input_checks':local_checks,'post_input_cross_party_gates':0,
            'retained_source_programs_reference_sealed_rule':True}
    (transfer/'audit.json').write_text(json.dumps(answer,indent=2)+'\n')
    print(json.dumps(answer,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--acquisition',type=Path,required=True);p.add_argument('--transfer',type=Path,required=True)
    a=p.parse_args();audit(a.acquisition.resolve(),a.transfer.resolve())
