from fractions import Fraction
import copy,hashlib,itertools,json,time
import numpy as np

def content_id(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()

class Counter:
    def __init__(self):
        self.projector_calls=0;self.residual_evaluations=0;self.coefficient_fits=0;self.interface_calls=0;self.peak_basis_bytes=0
        self.small_resolvent_solves=0
    def json(self):return vars(self).copy()

class Operations:
    def __init__(self,contexts,rule,counter):self.contexts=contexts;self.rule=rule;self.counter=counter
    def project(self,value,letter):
        self.counter.projector_calls+=1;z=self.contexts[0 if letter=='P' else 1]
        out=np.zeros_like(value)
        for term in self.rule['terms']:
            v=np.eye(len(value),dtype=complex)
            for token in term['word']:v=v@({'H':value,'Z':z}[token])
            out+=float(Fraction(*term['coefficient']))*v
        # The declared domain is the real Hilbert space of Hermitian matrices.
        # Keep that type exact in floating point instead of letting tiny skew
        # components become normalized into spurious response directions.
        return (out+out.conj().T)/2
    def word(self,value,word):
        for token in word:value=self.project(value,token)
        return value
    def cycle(self,value,word):
        # The acquired word acts on the anchor's image. Explicitly enforce that
        # input type for numerical probes: full-space T=P Q P is self-adjoint.
        # This projection is charged and shared by both response-based solvers.
        return self.word(self.project(value,'P'),word)
    def residual(self,value):
        self.counter.residual_evaluations+=1
        return np.concatenate([(z@value-value@z).reshape(-1) for z in self.contexts])

def real_system(v):return np.concatenate([v.real,v.imag],axis=0)

def fit_affine(v,directions,ops):
    ops.counter.coefficient_fits+=1
    target=-ops.residual(v)
    matrix=np.stack([ops.residual(d) for d in directions],axis=1)
    coefficient=np.linalg.lstsq(real_system(matrix),real_system(target),rcond=None)[0]
    out=v+sum((c*d for c,d in zip(coefficient,directions)),start=np.zeros_like(v))
    return out,coefficient

def words(maximum=3):
    for length in range(1,maximum+1):
        for word in itertools.product('PQ',repeat=length):
            if all(a!=b for a,b in zip(word,word[1:])):yield list(word)

def certify_interface(interface):
    a,b,c,d=[Fraction(*x) for x in interface['implicit_coefficients']]
    # N(x)*(1-x)=D(x), D(x)=-(c+d*x); exact rational polynomial check.
    if any([a+c,b-a+d,-b]) or a==0:raise ValueError('Correction-interface algebraic certificate failed')
    if interface['cycle']!=['Q','P']:raise ValueError('Cycle lacks the required anchored sandwich certificate')
    return {'valid':True,'identity':'learned_alpha(lambda)*(1-lambda)=1',
            'assumptions':['P,Q orthogonal projectors','anchor v=P(h)','T=P Q P restricted to range(P)',
                           'response mode T(d)=lambda*d','lambda<1'],
            'conclusion':'v+alpha*(T(v)-v) removes a single transient mode and preserves the common fixed component',
            'exact_rational_polynomial_zero':[str(a+c),str(b-a+d),str(-b)]}

def law(interface,g00,g01,counter=None):
    coeff=[float(Fraction(*x)) for x in interface['implicit_coefficients']]
    numerator=coeff[0]*g00+coeff[1]*g01
    denominator=-coeff[2]*g00-coeff[3]*g01
    if abs(denominator)<1e-12*max(abs(g00),1e-100):raise ValueError('Response correction denominator is degenerate')
    if counter is not None:counter.interface_calls+=1
    return numerator/denominator

def acquire_interface(examples,rule,tolerance=1e-8):
    started=time.perf_counter();candidates=[]
    for word in words():
        observations=[];counter=Counter();errors=[]
        for h,zs in examples:
            ops=Operations(zs,rule,counter);v=ops.project(h,'P');w=ops.word(v,word);d=w-v
            if np.linalg.norm(d)<1e-12:
                errors.append(float(np.linalg.norm(ops.residual(v))));continue
            out,coef=fit_affine(v,[d],ops);error=float(np.linalg.norm(ops.residual(out)));errors.append(error)
            td=ops.cycle(d,word);g00=float(np.vdot(d,d).real);g01=float(np.vdot(d,td).real)
            collinear=float(np.linalg.norm(td-g01/g00*d))
            observations.append({'coefficient':float(coef[0]),'g00':g00,'g01':g01,
                                 'single_mode_error':collinear,'joint_residual':error})
        candidates.append({'word':word,'observations':observations,'maximum_residual':max(errors),
                           'counters':counter.json(),'admitted':len(observations)==len(examples) and max(errors)<tolerance})
    admissible=[c for c in candidates if c['admitted']]
    if not admissible:raise ValueError('No correction cycle in admitted word grammar')
    chosen=min(admissible,key=lambda c:(len(c['word']),c['word']))
    rows=[]
    for record in chosen['observations']:
        x=record['g01']/record['g00'];y=record['coefficient'];rows.append([1.,x,y,y*x])
    _,singular,vh=np.linalg.svd(np.array(rows),full_matrices=False)
    coefficients=vh[-1];pivot=next(i for i,c in enumerate(coefficients) if abs(c)>1e-8)
    coefficients/=coefficients[pivot]
    rational=[Fraction(float(c)).limit_denominator(64) for c in coefficients]
    interface={'cycle':chosen['word'],'implicit_coefficients':[[x.numerator,x.denominator] for x in rational],
               'feature_grammar':['g00','g01','alpha*g00','alpha*g01'],
               'response_features':'g00=<d,d>; g01=<d,Td>; d=T(v)-v',
               'origin':'word enumeration, joint-requirement affine fitting, rational relation discovery'}
    interface['certificate']=certify_interface(interface);interface['id']=content_id(interface)
    return interface,{'candidate_programs':candidates,'interface_fit_singular_values':singular.tolist(),
                      'acquisition_wall_seconds':time.perf_counter()-started}

def orthogonal_remainder(w,basis):
    w=(w+w.conj().T)/2
    for _ in range(2):
        for q in basis:w-=float(np.vdot(q,w).real)*q
    return w

def decode_modes(basis,images,v,d,config):
    matrix=np.array([[np.vdot(q,tq).real for tq in images] for q in basis])
    vals,vecs=np.linalg.eigh((matrix+matrix.T)/2);modes=[];errors=[];ignored=[]
    for index,value in enumerate(vals):
        q=sum((vecs[j,index]*x for j,x in enumerate(basis)),start=np.zeros_like(v))
        tq=sum((vecs[j,index]*x for j,x in enumerate(images)),start=np.zeros_like(v))
        beta=float(np.vdot(q,d).real);error=float(np.linalg.norm(tq-value*q));errors.append(error)
        if value>=1-config['near_fixed_mode_threshold']:
            if abs(beta)>config['allowed_near_fixed_residual_amplitude']:raise ValueError('Unresolved near-fixed response mode')
            ignored.append({'eigenvalue':float(value),'residual_amplitude':beta});continue
        if value< -1e-8:raise ValueError('Cycle response is not a positive contraction')
        modes.append({'value':float(value),'vector':q,'beta':beta,'mode_residual':error})
    gram=np.array([[np.vdot(q,w).real for w in basis] for q in basis])
    orthogonality=float(np.linalg.norm(gram-np.eye(len(basis))))
    return modes,{'rank':len(basis),'transient_modes':len(modes),'mode_residual':max(errors,default=0.),
                  'basis_orthogonality_error':orthogonality,'ignored_near_fixed':ignored}

def sense_modes(v,ops,cycle,config,interface):
    w=ops.cycle(v,cycle);d=w-v;size=float(np.linalg.norm(d))
    if size<config['response_rank_tolerance']:return [],{'rank':0,'closure_residual':0.,'mode_residual':0.},d
    basis=[d/size];images=[];closure=0.;complete=False;stopping=None;attempts=0
    for j in range(config['maximum_response_basis']):
        q=basis[j];tq=ops.cycle(q,cycle);images.append(tq)
        remainder=orthogonal_remainder(tq.copy(),basis);closure=float(np.linalg.norm(remainder))
        ops.counter.peak_basis_bytes=max(ops.counter.peak_basis_bytes,sum(q.nbytes for q in basis+images))
        modes,meta=decode_modes(basis,images,v,d,config);attempts+=1
        candidate=v.copy()
        for mode in modes:candidate+=law(interface,1.,mode['value'],ops.counter)*mode['beta']*mode['vector']
        residual=float(np.linalg.norm(ops.residual(candidate)))
        # Modes belong to B=U*T*U, not necessarily the entire T. Full-space Ritz
        # residual is diagnostic; joint success plus correction-space provenance
        # certifies the result (see CORRECTION-CERTIFICATE.md).
        valid=meta['basis_orthogonality_error']<config['projection_error_tolerance']
        if valid and residual<config['relation_stopping_tolerance']:
            complete=True;stopping='observed_joint_contract_and_projected_response_certificate';break
        if closure<config['response_rank_tolerance']:
            complete=True;stopping='response_subspace_closed';break
        if len(basis)>=config['maximum_response_basis']:break
        basis.append(remainder/closure)
    if not complete:raise ValueError('Response-basis cap reached before closure')
    modes,meta=decode_modes(basis,images,v,d,config)
    if meta['basis_orthogonality_error']>config['projection_error_tolerance']:
        raise ValueError('Response modes fail numerical applicability certificate')
    meta.update({'closure_residual':closure,'sensing_stopping':stopping,'sensing_correction_attempts':attempts})
    return modes,meta,d

def consolidate(examples,rule,interface,config):
    started=time.perf_counter();records=[];counter=Counter()
    for h,zs in examples:
        ops=Operations(zs,rule,counter);v=ops.project(h,'P')
        modes,meta,d=sense_modes(v,ops,interface['cycle'],config,interface)
        directions=[mode['beta']*mode['vector'] for mode in modes]
        out,fitted=fit_affine(v,directions,ops)
        predictions=[law(interface,1.,m['value'],counter) for m in modes]
        identifiable=np.array([abs(m['beta'])>config['response_rank_tolerance'] for m in modes])
        coefficient_error=abs(np.array(predictions)-fitted)/np.maximum(1.,abs(fitted))
        relative=float(np.max(coefficient_error[identifiable],initial=0.))
        contribution=sum(((a-b)*v for a,b,v in zip(predictions,fitted,directions)),start=np.zeros_like(h))
        contribution_error=float(np.linalg.norm(contribution))
        residual=float(np.linalg.norm(ops.residual(out)))
        if relative>1e-7 or max(residual,contribution_error)>config['projection_error_tolerance']:
            raise ValueError('Fitted multimode coefficients do not match retained interface')
        records.append({'modes':[{k:x for k,x in m.items() if k!='vector'} for m in modes],
                        'fitted_coefficients':fitted.tolist(),'retained_interface_predictions':predictions,
                        'maximum_relative_coefficient_error':relative,'unidentifiable_mode_count':int((~identifiable).sum()),
                        'coefficient_contribution_error':contribution_error,'joint_residual':residual,'response':meta})
    # Generic consolidation replaces every matched scalar coefficient in the
    # solved linear correction program with the same retained interface call.
    program={'operation':'affine_correction','anchor':'project_first_requirement(h)',
             'directions':'sensed_mode_vector * residual_amplitude',
             'coefficient_program':{'operation':'map','callee_interface_id':interface['id'],
                                    'inputs':['mode_norm_squared','mode_response_inner_product']},
             'reduction':'anchor + sum(coefficient * direction)',
             'cycle':interface['cycle'],'probe_input_type_adapter':'project_first_requirement',
             'interface_scope':'Eigenvalues of the projected self-adjoint response operator U*T*U',
             'success_certificate':'Correction lies in a residual Krylov space orthogonal to joint fixed points; admit by original joint requirements',
             'origin':'coefficient-call consolidation over solved multimode programs'}
    program['id']=content_id(program)
    return program,{'examples':records,'counters':counter.json(),'consolidation_wall_seconds':time.perf_counter()-started}

def retained(h,zs,rule,interface,program,config,override=None):
    if program['coefficient_program']['callee_interface_id']!=interface['id']:raise ValueError('Interface dependency mismatch')
    counter=Counter();ops=Operations(zs,rule,counter);v=ops.project(h,'P')
    modes,meta,d=sense_modes(v,ops,program['cycle'],config,interface);out=v.copy();events=[]
    for mode in modes:
        alpha=law(interface,1.,mode['value'],counter) if override is None else override
        out+=alpha*mode['beta']*mode['vector']
        events.append({'eigenvalue':mode['value'],'residual_amplitude':mode['beta'],'coefficient':alpha})
    residual=float(np.linalg.norm(ops.residual(out)))
    return out,{'counters':counter.json(),'response':meta,'corrections':events,'observed_joint_residual':residual,
                'constructor_id':program['id'],'interface_id':interface['id']}

def adaptive(h,zs,rule,cycle,config):
    counter=Counter();ops=Operations(zs,rule,counter);v=ops.project(h,'P');d=ops.cycle(v,cycle)-v
    if np.linalg.norm(d)<1e-14:return v,{'counters':counter.json(),'iterations':0}
    basis=[d/np.linalg.norm(d)];out=v
    # Fit at each expansion and stop by observable requirements; no oracle access.
    for j in range(config['maximum_response_basis']):
        out,coeffs=fit_affine(v,basis,ops)
        residual=float(np.linalg.norm(ops.residual(out)))
        counter.peak_basis_bytes=max(counter.peak_basis_bytes,sum(q.nbytes for q in basis))
        if residual<config['relation_stopping_tolerance']:
            return out,{'counters':counter.json(),'iterations':j+1,'observed_joint_residual':residual,'coefficients':coeffs.tolist()}
        tq=ops.cycle(basis[j],cycle);w=orthogonal_remainder(tq,basis);norm=float(np.linalg.norm(w))
        if norm<config['response_rank_tolerance']:break
        basis.append(w/norm)
    return out,{'counters':counter.json(),'iterations':len(basis),'observed_joint_residual':float(np.linalg.norm(ops.residual(out))),
                'stopping':'basis exhausted or cap reached'}

def alternating(h,zs,rule,cycle,config):
    counter=Counter();ops=Operations(zs,rule,counter);out=ops.project(h,'P')
    for i in range(8192):
        out=ops.word(out,cycle);residual=float(np.linalg.norm(ops.residual(out)))
        if residual<config['relation_stopping_tolerance']:break
    return out,{'counters':counter.json(),'iterations':i+1,'observed_joint_residual':residual,'cycle_cap':8192}

def compiled_retained(h,zs,rule,interface,program,config):
    """Lower the same learned rational scalar law to a small response matrix.

    N(B) D(B)^+ acts on response coordinates. This supplied compiler lowering
    changes the numerical backend, not the acquired coefficients or objective.
    Its small linear solves are charged explicitly, not counted as free reuse.
    """
    if program['coefficient_program']['callee_interface_id']!=interface['id']:raise ValueError('Dependency mismatch')
    counter=Counter();ops=Operations(zs,rule,counter);v=ops.project(h,'P');d=ops.cycle(v,program['cycle'])-v
    norm=float(np.linalg.norm(d))
    if norm<config['response_rank_tolerance']:return v,{'counters':counter.json(),'rank':0}
    basis=[d/norm];images=[];coeff=[float(Fraction(*x)) for x in interface['implicit_coefficients']]
    a,b,c,e=coeff;output=v
    for j in range(config['maximum_response_basis']):
        tq=ops.cycle(basis[j],program['cycle']);images.append(tq)
        B=np.array([[np.vdot(q,t).real for t in images] for q in basis]);B=(B+B.T)/2
        beta=np.array([np.vdot(q,d).real for q in basis]);identity=np.eye(len(basis))
        numerator=a*identity+b*B;denominator=-c*identity-e*B
        weights=numerator@np.linalg.lstsq(denominator,beta,rcond=config['near_fixed_mode_threshold'])[0]
        counter.small_resolvent_solves+=1;counter.interface_calls+=1
        output=v+sum((weight*q for weight,q in zip(weights,basis)),start=np.zeros_like(v))
        residual=float(np.linalg.norm(ops.residual(output)))
        counter.peak_basis_bytes=max(counter.peak_basis_bytes,sum(q.nbytes for q in basis+images)+B.nbytes+numerator.nbytes+denominator.nbytes)
        if residual<config['relation_stopping_tolerance']:
            gram=np.array([[np.vdot(q,w).real for w in basis] for q in basis])
            if np.linalg.norm(gram-identity)>config['projection_error_tolerance']:raise ValueError('Projected response basis not orthonormal')
            return output,{'counters':counter.json(),'rank':len(basis),'observed_joint_residual':residual,
                           'backend':'Learned rational interface lifted to N(B) D(B)^+',
                           'constructor_id':program['id'],'interface_id':interface['id']}
        remainder=orthogonal_remainder(tq.copy(),basis);size=float(np.linalg.norm(remainder))
        if size<config['response_rank_tolerance']:break
        basis.append(remainder/size)
    return output,{'counters':counter.json(),'rank':len(images),'observed_joint_residual':float(np.linalg.norm(ops.residual(output))),
                   'stopping':'response basis exhausted or cap reached'}
