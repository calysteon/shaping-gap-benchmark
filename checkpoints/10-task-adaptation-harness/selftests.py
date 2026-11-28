"""Behavioral checks for persistence, isolation, bounded buffers and rollback."""
from pathlib import Path
import contextlib,copy,io,json,shutil,tempfile
import numpy as np
from shaping_harness import Harness,Config,TaskSpec,Step
from shaping_harness.tasks import LineReachTask
from shaping_harness.operator_task import InterferenceTask
from shaping_harness.operator_learner import InterferenceLearner
from shaping_harness.core import evaluate
from shaping_harness.evaluation import terminal_evaluation
from shaping_harness.io import write_json,write_npz,fingerprint

class GuardTask:
    def __init__(self):self.spec=TaskSpec('guard-test',1,('old','overfit'),1)
    def reset(self,seed):self.preferred=int(7300000<=seed<7310000);return np.array([float(self.preferred)])
    def step(self,action):return Step(None,float(action==self.preferred),True,action==self.preferred)
    def close(self):pass

class OverfitLearner:
    def __init__(self,phase=0):self.phase=phase
    @classmethod
    def initialize(cls,observations,actions,seed):return cls()
    def act(self,observation,explore,rng):return self.phase,0.,0.
    def update(self,batch,rng,learning_rate):self.phase=1;return 0.
    def proposals(self,*args):return []
    def clone(self):return copy.deepcopy(self)
    def immutable_signature(self):return 'fixed-test-source'
    def signature(self):return fingerprint({'phase':self.phase})
    def counters(self):return {}
    def restore_counters(self,values):pass
    def state_bytes(self):return {'active_components':1,'acquired_array_bytes':8}
    def save(self,path):write_npz(path,{'phase':np.array(self.phase)})
    @classmethod
    def load(cls,path,shared=None):
        with np.load(path) as f:return cls(int(f['phase']))

def config():
    return Config(seed=901,arm='interface',updates=4,batch_steps=64,checkpoint_every=2,proposal_every=2,
                  calibration_steps=64,selection_episodes=4,protection_episodes=4,terminal_episodes=8)

def main():
    results={}
    with tempfile.TemporaryDirectory(prefix='shaping-harness-test-') as folder,contextlib.redirect_stdout(io.StringIO()):
        root=Path(folder);cfg=config()
        a=Harness.create(root/'full',LineReachTask,cfg,'line-reach');a.run()
        b=Harness.create(root/'split',LineReachTask,cfg,'line-reach');b.run(2)
        try:terminal_evaluation(root/'split');isolated=False
        except FileNotFoundError:isolated=True
        assert isolated
        b=Harness.resume(root/'split',LineReachTask);b.run()
        assert a.learner.signature()==b.learner.signature() and a.retained.signature()==b.retained.signature()
        assert a.rng.bit_generator.state==b.rng.bit_generator.state
        assert a.meta['next_work_seed']==b.meta['next_work_seed']
        assert a.learner.optimizer.t==b.learner.optimizer.t
        for name in a.learner.optimizer.m:
            assert np.array_equal(a.learner.optimizer.m[name],b.learner.optimizer.m[name])
            assert np.array_equal(a.learner.optimizer.v[name],b.learner.optimizer.v[name])
        results['numeric_control_update_boundary_resume_bit_exact']=True
        results['terminal_refused_before_adaptation_seal']=True
        # A custom matrix-valued learner uses exactly the same harness lifecycle.
        ocfg=Config(seed=902,updates=3,batch_steps=12,checkpoint_every=1,proposal_every=1,
                    calibration_steps=8,selection_episodes=4,protection_episodes=4,terminal_episodes=8)
        x=Harness.create(root/'op-full',InterferenceTask,ocfg,'operators',InterferenceLearner);x.run()
        y=Harness.create(root/'op-split',InterferenceTask,ocfg,'operators',InterferenceLearner);y.run(1)
        y=Harness.resume(root/'op-split',InterferenceTask);y.run()
        assert x.learner.signature()==y.learner.signature() and x.retained.signature()==y.retained.signature()
        assert x.learner.counters()==y.learner.counters()
        assert x.learner.state['phase']==2 and len(x.learner.state['buffer'])<=32
        before=x.learner.signature();evaluate(InterferenceTask,x.learner,[7550010,7550011]);assert x.learner.signature()==before
        results['constructor_update_boundary_resume_bit_exact']=True
        results['readonly_evaluation_does_not_adapt']=True
        results['constructor_experience_buffer_cap_enforced']=True
        shutil.copytree(root/'split',root/'corrupt')
        with (root/'corrupt/current/worker.npz').open('ab') as f:f.write(b'corrupt')
        try:Harness.resume(root/'corrupt',LineReachTask);detected=False
        except ValueError:detected=True
        assert detected;results['corrupted_state_rejected']=True
        class Different(LineReachTask):
            def __init__(self):
                super().__init__();self.spec=TaskSpec('different-task',3,('left','hold','right'),40)
        try:Harness.resume(root/'split',Different);detected=False
        except ValueError:detected=True
        assert detected;results['mismatched_task_rejected']=True
        gcfg=Config(seed=903,arm='interface',updates=1,batch_steps=4,checkpoint_every=1,proposal_every=1,
                    calibration_steps=4,selection_episodes=4,protection_episodes=4,terminal_episodes=8,protection_drop=0)
        g=Harness.create(root/'guard',GuardTask,gcfg,'guard-test',OverfitLearner);original=g.retained.signature();g.run()
        gate=json.loads((root/'guard/events/gate-0001.json').read_text())
        assert gate['reason']=='protection_regression' and not gate['retention_accepted']
        assert g.retained.signature()==original and g.learner.signature()!=original
        results['selection_overfit_rejected_and_deployment_preserved']=True
    answer={'passed':True,'checks':results}
    out=Path(__file__).parent/'SELFTESTS.json';write_json(out,answer);print(json.dumps(answer,indent=2))

if __name__=='__main__':main()
