"""Continue acquisition in a new session, leaving the preceding evidence intact."""
from dataclasses import asdict
from pathlib import Path
import argparse,copy,json
from shaping_harness import Harness
from shaping_harness.core import metric_key
from shaping_harness.tasks import task_factory
from shaping_harness.io import sha,write_json,append_json

def continue_session(parent,out,additional_updates,terminal_seed_start=None):
    parent=Path(parent);out=Path(out)
    if additional_updates<1:raise ValueError('Additional experience must be positive')
    seal=json.loads((parent/'adaptation-seal.json').read_text())
    for name,digest in seal['files_sha256'].items():
        if sha(parent/name)!=digest:raise ValueError('Parent session no longer matches its seal')
    old_meta=json.loads((parent/'current/session.json').read_text());factory=task_factory(old_meta['task_factory'])
    old=Harness.resume(parent,factory)
    config=copy.deepcopy(old.config);config.updates=old.meta['update']+additional_updates
    # Earlier tests never become fresh evaluation for the new phase.
    config.terminal_seed_start=terminal_seed_start or old.config.terminal_seed_start+10000
    if config.terminal_seed_start<old.config.terminal_seed_start+old.config.terminal_episodes:
        raise ValueError('New terminal window overlaps its parent')
    out.mkdir(parents=True,exist_ok=False)
    for name in ['current','snapshots','events']:(out/name).mkdir()
    metadata=copy.deepcopy(old.meta);metadata['config']=asdict(config)
    metadata['parent_session']={'name':parent.name,'adaptation_seal_sha256':sha(parent/'adaptation-seal.json'),
                                'worker_signature':old.learner.signature(),'retained_signature':old.retained.signature(),
                                'continued_at_update':old.meta['update'],'inherited_costs':old.meta['costs']}
    result=Harness(out,factory,config,old.learner,old.retained,metadata)
    selection=result._evaluate(result.retained,'selection');protection=result._evaluate(result.retained,'protection')
    result.meta['retained_key']=list(metric_key(selection));result.meta['protection_peak']=max(result.meta['protection_peak'],protection['successes'])
    write_json(out/'initial-selection.json',selection);write_json(out/'initial-protection.json',protection)
    result.retained.save(out/'initial.npz');path=f"snapshots/u{result.meta['update']:04d}.npz";result.retained.save(out/path)
    append_json(out/'snapshots.jsonl',{'update':result.meta['update'],'path':path,'policy_signature':result.retained.signature(),
                 'work_steps':result.meta['costs']['work']['steps'],'work_ticks':result.meta['costs']['work']['ticks']})
    result.meta['last_snapshot']=path;result._save();result.run();return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--from',dest='parent',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--additional-updates',type=int,required=True)
    p.add_argument('--terminal-seed-start',type=int)
    a=p.parse_args();continue_session(a.parent,a.out,a.additional_updates,a.terminal_seed_start)

if __name__=='__main__':main()
