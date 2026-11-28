"""Fixed multi-initialization harness validation. All train before any test."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import argparse,json,os,subprocess,sys,time

HERE=Path(__file__).resolve().parent
def invoke(command,log):
    env=os.environ.copy();env.update(PYTHONPATH=str(HERE),OPENBLAS_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    with log.open('w') as stream:
        result=subprocess.run([sys.executable,'-m','shaping_harness',*command],cwd=HERE,env=env,stdout=stream,stderr=subprocess.STDOUT)
    if result.returncode:raise RuntimeError(f'Command failed; inspect {log}')

def main(root):
    root.mkdir(parents=True,exist_ok=False);plan=json.loads((HERE/'PLAN.json').read_text());cfg=plan['config']
    jobs=[(arm,seed,root/f'doom-{arm}-{seed}') for seed in cfg['controller_seeds'] for arm in cfg['arms']]
    started=time.perf_counter()
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures={pool.submit(invoke,['run','--task','doom','--out',str(path),'--seed',str(seed),'--arm',arm],root/(path.name+'-adapt.log')):(arm,seed,path)
                 for arm,seed,path in jobs}
        for future in as_completed(futures):
            future.result();arm,seed,path=futures[future]
            print(json.dumps({'phase':'adaptation_complete','arm':arm,'seed':seed,'wall_seconds':time.perf_counter()-started}),flush=True)
    for _,_,path in jobs:assert (path/'adaptation-seal.json').exists()
    (root/'ALL-ADAPTATION-SEALED.json').write_text(json.dumps({'runs':[str(p.name) for _,_,p in jobs],
        'no_terminal_evaluation_yet':True,'elapsed_seconds':time.perf_counter()-started},indent=2)+'\n')
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures={pool.submit(invoke,['evaluate','--run',str(path)],root/(path.name+'-terminal.log')):(arm,seed,path) for arm,seed,path in jobs}
        for future in as_completed(futures):
            future.result();arm,seed,path=futures[future];data=json.loads((path/'terminal.json').read_text())
            print(json.dumps({'phase':'terminal_complete','arm':arm,'seed':seed,'initial':data['initial_successes'],'final':data['final_successes']}),flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures={pool.submit(invoke,['verify','--run',str(path)],root/(path.name+'-verify.log')):(arm,seed,path) for arm,seed,path in jobs}
        for future in as_completed(futures):
            future.result();arm,seed,path=futures[future];print(json.dumps({'phase':'verified','arm':arm,'seed':seed}),flush=True)
    records=[]
    for arm,seed,path in jobs:
        t=json.loads((path/'terminal.json').read_text());m=json.loads((path/'current/session.json').read_text())
        records.append({'arm':arm,'seed':seed,'initial_successes':t['initial_successes'],'final_successes':t['final_successes'],
          'delta':t['success_delta'],'primary_quality_met':t['final_successes']>=80 and t['success_delta']>=30,
          'retained_updates':m['retained_updates'],'attempted_rebindings':m['attempted_rebindings'],'accepted_rebindings':m['accepted_rebindings'],
          'costs':m['costs'],'state_bytes':m['state_bytes'],'learner_counters':m['learner_counters'],
          'terminal_work':t['terminal_work'],'verification':json.loads((path/'VERIFICATION.json').read_text())})
    summary={'protocol':plan['id'],'records':records,'total_wall_seconds':time.perf_counter()-started,
             'all_adaptation_sealed_before_any_terminal_evaluation':True,
             'joint_primary_all_seeds_met':all(r['primary_quality_met'] for r in records if r['arm']=='joint')}
    (root/'RESULTS.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);main(p.parse_args().out.resolve())
