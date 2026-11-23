"""Generic relation-goal compilation using acquired expression rules."""
import numpy as np
from source_inputs import balanced_reflection,sign


def compile_goals(maps,goals,engine):
    values={};trace=[]
    for goal in goals:
        value=maps[goal['source_map']].copy()
        expression={'operation':'source_map','index':goal['source_map']}
        for name,character in goal['relations']:
            value=engine.project(value,values[name],character)
            expression={'operation':'acquired_rule','rule_id':engine.events[-1]['rule_id'],
                        'relation_sign':character,'left_interface':name,'input':expression}
        value=balanced_reflection(value) if goal['balanced'] else sign(value)
        errors={'involution':float(np.max(abs(value@value-np.eye(len(value))))),
                'Hermiticity':float(np.max(abs(value-value.conj().T)))}
        for other,character in goal['relations']:
            errors[f'relation_to_{other}']=float(np.max(abs(values[other]@value-character*value@values[other])))
        if max(errors.values())>1e-8:raise ValueError(f'Compiled goal failed: {errors}')
        values[goal['name']]=value
        trace.append({'name':goal['name'],'dimension':len(value),'goal':goal,
                      'program':{'operation':'balanced_reflection' if goal['balanced'] else 'spectral_sign','input':expression},
                      'verified_errors':errors})
    return values,trace


def magic_requirements():
    # Logical relations from the reproduced quantum reference, not source expressions.
    return [{'name':'Z1','source_map':0,'balanced':True,'relations':[]},
            {'name':'X1','source_map':1,'balanced':False,'relations':[('Z1',-1)]},
            {'name':'Z2','source_map':2,'balanced':True,'relations':[('Z1',1),('X1',1)]},
            {'name':'X2','source_map':3,'balanced':False,'relations':[('Z1',1),('X1',1),('Z2',-1)]}]


def one_port_requirements():
    return [{'name':'Z','source_map':0,'balanced':True,'relations':[]},
            {'name':'X','source_map':1,'balanced':False,'relations':[('Z',-1)]}]


def magic_square(values):
    x1,z1,x2,z2=[values[k] for k in ['X1','Z1','X2','Z2']]
    y1=1j*x1@z1;y2=1j*x2@z2
    return np.real_if_close(np.array([[-x1,-x2,x1@x2],[z2,z1,z1@z2],[x1@z2,z1@x2,y1@y2]])).real
