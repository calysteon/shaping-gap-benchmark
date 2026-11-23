"""Known three-party quantum protocol assembled over supplied local X/Z roles.

The topology/reference is provided; the source expressions for those roles
are produced by the separate construction engine.
"""
import itertools
import numpy as np

PROMISE=[(0,0,0),(0,1,1),(1,0,1),(1,1,0)]
H=np.array([[1,1],[1,-1]],complex)/np.sqrt(2)
S=np.diag([1,1j]).astype(complex)


def serial_matrix(matrix):return {'real':matrix.real.tolist(),'imag':matrix.imag.tolist()}
def restore_matrix(value):return np.array(value['real'])+1j*np.array(value['imag'])


def apply(state,matrix,wires):
    order=list(wires)+[i for i in range(6) if i not in wires]
    moved=state.reshape([2]*6).transpose(order)
    out=matrix@moved.reshape(2**len(wires),-1)
    return out.reshape([2]*6).transpose(np.argsort(order)).reshape(-1)


def positive_basis(pair):
    values,vectors=np.linalg.eigh(pair['Z'])
    zero=vectors[:,np.argmax(values)];one=pair['X']@zero
    basis=np.column_stack([zero,one])
    if np.max(abs(basis.conj().T@basis-np.eye(2)))>1e-8:raise ValueError('Invalid source role encoding')
    return basis


def controlled(matrix):
    out=np.eye(4,dtype=complex);out[2:,2:]=matrix;return out


def prepare(pairs):
    gates=[]
    for p,pair in enumerate(pairs):
        gates.append({'owner':'shared_preparation','role':'source_Z_positive_state','wires':[p],
                      'matrix':serial_matrix(positive_basis(pair))})
    hadamard=(pairs[0]['X']+pairs[0]['Z'])/np.sqrt(2)
    gates.append({'owner':'shared_preparation','role':'source_Hadamard','wires':[0],'matrix':serial_matrix(hadamard)})
    z=pairs[0]['Z'];plus=(np.eye(2)+z)/2;minus=(np.eye(2)-z)/2
    for p in [1,2]:
        matrix=np.kron(plus,np.eye(2))+np.kron(minus,pairs[p]['X'])
        gates.append({'owner':'shared_preparation','role':'source_controlled_X','wires':[0,p],'matrix':serial_matrix(matrix)})
    return gates


def local_program(pair,party,local_input):
    anc=party+3;gates=[{'owner':f'party{party}','role':'readout_H','wires':[anc],'matrix':serial_matrix(H)}]
    if local_input:
        gates.append({'owner':f'party{party}','role':'controlled_source_Z','wires':[anc,party],'matrix':serial_matrix(controlled(pair['Z']))})
    gates.append({'owner':f'party{party}','role':'controlled_source_X','wires':[anc,party],'matrix':serial_matrix(controlled(pair['X']))})
    if local_input:gates.append({'owner':f'party{party}','role':'readout_phase_i','wires':[anc],'matrix':serial_matrix(S)})
    gates.append({'owner':f'party{party}','role':'readout_H','wires':[anc],'matrix':serial_matrix(H)})
    return gates


def circuit(pairs,inputs):
    state=np.zeros(64,complex);state[0]=1;trace=[]
    for gate in prepare(pairs):
        state=apply(state,restore_matrix(gate['matrix']),gate['wires']);trace.append({'stage':'before_inputs',**gate})
    trace.append({'event':'input_boundary','local_inputs':list(inputs),'contract':'Each party sees only its own input bit'})
    for p,local in enumerate(inputs):
        for gate in local_program(pairs[p],p,local):
            assert set(gate['wires'])<={p,p+3}
            state=apply(state,restore_matrix(gate['matrix']),gate['wires']);trace.append({'stage':'after_inputs',**gate})
    p=(abs(state.reshape(8,8))**2).sum(0)
    return p,trace,state


def projector_probabilities(pairs,inputs):
    bases=[positive_basis(pair) for pair in pairs]
    def tensor(vectors):
        result=np.ones(1,complex)
        for vector in vectors:result=np.kron(result,vector)
        return result
    state=(tensor([b[:,0] for b in bases])+tensor([b[:,1] for b in bases]))/np.sqrt(2)
    output=[]
    for outcome in range(8):
        projection=np.ones((1,1),complex)
        for p,(pair,local) in enumerate(zip(pairs,inputs)):
            observable=1j*pair['X']@pair['Z'] if local else pair['X']
            bit=(outcome>>(2-p))&1
            projection=np.kron(projection,(np.eye(2)+(-1)**bit*observable)/2)
        output.append(float(np.vdot(state,projection@state).real))
    return np.array(output)


def winning(inputs,outcome):return outcome.bit_count()%2==(sum(inputs)//2)%2


def reproduce_reference(rng,samples):
    x=np.array([[0,1],[1,0]],float);z=np.diag([1,-1]).astype(float)
    pairs=[{'X':x,'Z':z} for _ in range(3)];records=[]
    for inputs in PROMISE:
        p,trace,state=circuit(pairs,inputs);ref=projector_probabilities(pairs,inputs)
        mask=np.array([winning(inputs,i) for i in range(8)])
        assert np.max(abs(p-ref))<1e-10 and p[mask].sum()>1-1e-10
        counts=rng.multinomial(samples,p/p.sum())
        records.append({'inputs':inputs,'probabilities':p.tolist(),'counts':counts.tolist(),'exact_success':float(p[mask].sum()),
                        'wins':int(counts[mask].sum()),'trace':trace})
    scores=[]
    for strategy in itertools.product(range(4),repeat=3):
        count=0
        for inputs in PROMISE:
            parity=sum((strategy[p]>>inputs[p])&1 for p in range(3))%2
            count+=parity==(sum(inputs)//2)%2
        scores.append(count)
    assert max(scores)==3
    return {'records':records,'classical_strategies':64,'classical_maximum':[3,4],
            'classical_score_histogram':np.bincount(scores,minlength=5).tolist(),
            'quantum_wins':sum(r['wins'] for r in records),'quantum_samples':samples*4,
            'interpretation':'Known three-party Mermin-GHZ contract; ideal reference reproduced independently of source construction.'}
