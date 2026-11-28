from pathlib import Path
import copy,json
import numpy as np
from .operator_task import unpack
from .kernels.interference import (Counter,Operations,fit_affine,acquire_interface,consolidate,law,compiled_retained,certify_interface)
from .io import sha,fingerprint,write_npz

BASE=Path(__file__).resolve().parent/'assets/operators/base-library.json'
NUMERICS={'projection_error_tolerance':1e-8,'relation_stopping_tolerance':1e-11,'response_rank_tolerance':1e-11,
          'maximum_response_basis':32,'near_fixed_mode_threshold':1e-8,'allowed_near_fixed_residual_amplitude':1e-8,'rational_denominator_cap':64}

class InterferenceLearner:
    """Acquire one construction transaction per experience block.

    First acquire a scalar response interface from suitable observed problems;
    then consolidate its use on multiresponse problems into a higher program.
    This uses the existing experimental mechanism, not a supplied completed law.
    """
    def __init__(self,state=None,stats=None):
        self.rule=json.loads(BASE.read_text())['rules']['1']
        self.state=state or {'phase':0,'buffer':[],'interface':None,'program':None,'transactions':0,'last_event':None}
        self.stats=stats if stats is not None else {'projector_calls':0,'residual_evaluations':0,'coefficient_fits':0,'interface_calls':0,'small_resolvent_solves':0}
    @classmethod
    def initialize(cls,observations,actions,seed):return cls()
    def charge(self,counters):
        for key in self.stats:self.stats[key]+=int(counters.get(key,0))
    def act(self,observation,explore,rng):
        h,zs=unpack(observation)
        if self.state['phase']==2:
            value,details=compiled_retained(h,zs,self.rule,self.state['interface'],self.state['program'],NUMERICS)
            self.charge(details['counters']);return value,0.,0.
        counter=Counter();ops=Operations(zs,self.rule,counter);v=ops.project(h,'P')
        if self.state['phase']==1:
            interface=self.state['interface'];w=ops.cycle(v,interface['cycle']);d=w-v
            g00=float(np.vdot(d,d).real)
            if g00>1e-24:
                td=ops.cycle(d,interface['cycle']);g01=float(np.vdot(d,td).real)
                alpha=law(interface,g00,g01,counter);candidate=v+alpha*d
                if np.linalg.norm(ops.residual(candidate))<1e-8:
                    self.charge(counter.json());return candidate,0.,0.
        value=ops.project(v,'Q');self.charge(counter.json());return value,0.,0.
    def update(self,batch,rng,learning_rate):
        if self.state['phase']==2:return 0.
        for observation in batch[0]:
            if len(self.state['buffer'])<32:self.state['buffer'].append(np.asarray(observation).tolist())
        single=[];multiple=[]
        for observation in self.state['buffer']:
            h,zs=unpack(observation);counter=Counter();ops=Operations(zs,self.rule,counter)
            v=ops.project(h,'P');d=ops.cycle(v,['Q','P'])-v
            if np.linalg.norm(d)<1e-12:continue
            candidate,_=fit_affine(v,[d],ops);residual=float(np.linalg.norm(ops.residual(candidate)))
            self.charge(counter.json())
            if residual<1e-8 and len(single)<8:single.append((h,zs))
            if residual>=1e-8 and len(multiple)<4:multiple.append((h,zs))
        if self.state['phase']==0 and len(single)>=4:
            interface,trace=acquire_interface(single,self.rule);certify_interface(interface)
            for candidate in trace['candidate_programs']:self.charge(candidate['counters'])
            self.stats['coefficient_fits']+=1
            self.state.update(phase=1,interface=interface,transactions=self.state['transactions']+1,
                              last_event={'acquired':'response_interface','examples':len(single),'id':interface['id']})
        elif self.state['phase']==1 and len(multiple)>=2:
            program,trace=consolidate(multiple,self.rule,self.state['interface'],NUMERICS);self.charge(trace['counters'])
            self.state.update(phase=2,program=program,transactions=self.state['transactions']+1,
                              last_event={'acquired':'multimode_constructor','examples':len(multiple),'id':program['id'],
                                          'depends_on':self.state['interface']['id']})
            self.state['buffer']=[]
        return float(2-self.state['phase'])
    def proposals(self,batch,directory,update_number):return []
    def clone(self):return InterferenceLearner(copy.deepcopy(self.state),self.stats)
    def immutable_signature(self):return sha(BASE)
    def signature(self):return fingerprint(self.state)
    def counters(self):return self.stats.copy()
    def restore_counters(self,values):self.stats.update(values)
    def state_bytes(self):
        payload=json.dumps(self.state,sort_keys=True).encode()
        return {'source_array_bytes':BASE.stat().st_size,'fixed_array_bytes':0,'acquired_array_bytes':len(payload),
                'optimizer_array_bytes':0,'active_components':2,'construction_phase':self.state['phase'],
                'experience_examples':len(self.state['buffer']),'retained_interface_examples_cap':32}
    def save(self,path):
        write_npz(path,{'state_json':np.array(json.dumps(self.state,sort_keys=True)),
                        'counters_json':np.array(json.dumps(self.stats,sort_keys=True)),'base_sha256':np.array(sha(BASE))})
    @classmethod
    def load(cls,path,shared=None):
        with np.load(path,allow_pickle=False) as f:
            if str(f['base_sha256'])!=sha(BASE):raise ValueError('Inherited operator rule changed')
            state=json.loads(str(f['state_json']));stats=json.loads(str(f['counters_json']))
        return cls(state,shared.stats if shared is not None else stats)
