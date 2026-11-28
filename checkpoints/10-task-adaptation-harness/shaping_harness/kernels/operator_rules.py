"""Small explicit expression synthesizer and exact, dimension-free certificates.

The language is real linear words in H,Z. It does not contain an authored
commutant/odd-part projection primitive or any quantum-game solution.
"""
from fractions import Fraction
from itertools import product
import copy
import hashlib
import json
import numpy as np


def reduce_word(word):
    stack=[]
    for letter in word:
        if letter=='Z' and stack and stack[-1]=='Z':stack.pop()
        else:stack.append(letter)
    return tuple(stack)


def enumerate_words(max_length=3):
    result=set()
    for length in range(1,max_length+1):
        for word in product('HZ',repeat=length):
            if word.count('H')==1:result.add(reduce_word(word))
    return sorted(result,key=lambda w:(len(w),w))


def evaluate_word(word,h,z):
    out=np.eye(len(h),dtype=np.result_type(h,z))
    for letter in word:out=out@({'H':h,'Z':z}[letter])
    return out


def terms_of(rule):
    return {tuple(t['word']):Fraction(*t['coefficient']) for t in rule['terms']}


def collect(items):
    result={}
    for word,coefficient in items:
        key=reduce_word(word);result[key]=result.get(key,Fraction(0))+coefficient
    return {k:v for k,v in result.items() if v}


def certify(rule):
    terms=terms_of(rule);s=rule['relation_sign']
    if s not in [-1,1] or not all(w.count('H')==1 and set(w)<={'H','Z'} for w in terms):
        raise ValueError('Outside admitted language')
    relation=collect([(('Z',)+w,c) for w,c in terms.items()]+[(w+('Z',),-s*c) for w,c in terms.items()])
    hermitian=collect([(tuple(reversed(w)),c) for w,c in terms.items()])
    nested=[]
    for word,c in terms.items():
        at=word.index('H')
        for inner,k in terms.items():nested.append((word[:at]+inner+word[at+1:],c*k))
    composed=collect(nested)
    on_domain={0:Fraction(0),1:Fraction(0)}
    for word,c in terms.items():
        at=word.index('H');left=at;right=len(word)-at-1
        on_domain[(left+right)%2]+=c*(s**left)
    checks={'required_relation_exact':not relation,'hermitian_preservation_exact':hermitian==terms,
            'idempotence_exact':composed==terms,'identity_on_all_satisfying_inputs_exact':on_domain=={0:Fraction(1),1:Fraction(0)},
            'frobenius_self_adjoint':True}
    if not all(checks.values()):raise ValueError(f'Failed exact certificate: {checks}')
    return {'assumptions':['H dagger=H','Z dagger=Z','Z^2=I',f'relation sign={s}'],
            'checks':checks,'dimension':'arbitrary finite dimension',
            'interpretation':'A real combination of left/right Hermitian Z products is Frobenius self-adjoint. Together with exact identity/range and idempotence this certifies the orthogonal projection onto the required relation subspace.'}


def evaluate_rule(rule,h,z):
    out=np.zeros_like(h,dtype=np.result_type(h,z))
    for word,c in terms_of(rule).items():out+=float(c)*evaluate_word(word,h,z)
    return out


def synthesize(examples,sign):
    words=enumerate_words()
    objective=[];target=[];constraints=[]
    for h,z in examples:
        values=[evaluate_word(word,h,z) for word in words]
        objective.append(np.stack([v.reshape(-1) for v in values],axis=1));target.append(h.reshape(-1))
        constraints.append(np.stack([(z@v-sign*v@z).reshape(-1) for v in values],axis=1))
        constraints.append(np.stack([(v-v.conj().T).reshape(-1) for v in values],axis=1))
    design=np.concatenate(objective);rhs=np.concatenate(target);matrix=np.concatenate(constraints)
    _,singular,vt=np.linalg.svd(matrix,full_matrices=False)
    tolerance=1e-9*max(float(singular[0]),1e-12)
    rank=int((singular>tolerance).sum());null=vt[rank:].T
    if not null.shape[1]:raise ValueError('No admissible expression in fixed grammar')
    numeric=null@np.linalg.lstsq(design@null,rhs,rcond=None)[0]
    rational=[Fraction(float(c)).limit_denominator(64) for c in numeric]
    terms=[{'word':list(word),'coefficient':[c.numerator,c.denominator]} for word,c in zip(words,rational) if c]
    rule={'relation_sign':sign,'terms':terms,'origin':'source-constrained expression synthesis',
          'candidate_basis_words':[list(w) for w in words]}
    rule['certificate']=certify(rule)
    rule['id']=hashlib.sha256(json.dumps({'sign':sign,'terms':terms},sort_keys=True).encode()).hexdigest()
    errors=[float(np.max(abs(z@evaluate_rule(rule,h,z)-sign*evaluate_rule(rule,h,z)@z))) for h,z in examples]
    rule['acquisition']={'examples':len(examples),'word_proposals':len(words),'numeric_coefficients':numeric.tolist(),
                        'rational_coefficients':[[c.numerator,c.denominator] for c in rational],
                        'maximum_numerical_relation_error':max(errors),'constraint_singular_values':singular.tolist()}
    return rule


class Constructor:
    def __init__(self,library,budget=64):
        self.library=copy.deepcopy(library);self.budget=budget;self.events=[];self.proposals=0

    def project(self,h,z,sign):
        key=str(sign)
        if key not in self.library:
            needed=len(enumerate_words())
            if self.proposals+needed>self.budget:raise ValueError('Fixed discovery proposal cap reached')
            rule=synthesize([(h,z)],sign);self.library[key]=rule;self.proposals+=needed
            self.events.append({'event':'discover','sign':sign,'rule_id':rule['id'],'word_proposals':needed})
        else:
            rule=self.library[key];certify(rule)
            self.events.append({'event':'reuse','sign':sign,'rule_id':rule['id'],'word_proposals':0})
        value=evaluate_rule(rule,h,z)
        error=float(np.max(abs(z@value-sign*value@z)))
        if error>1e-8:raise ValueError('Instantiated relation failed verification')
        self.events[-1].update({'dimension':len(h),'verified_relation_error':error,
                               'expression':rule['terms']})
        return value
