from pathlib import Path
import subprocess,sys,json,time
root=Path(__file__).resolve().parent
cases=[(81,'interface'),(82,'joint'),(82,'interface'),(83,'joint'),(83,'interface')]
records=[]
for seed,arm in cases:
    folder=root/'runs'/f'v1-seed{seed}-{arm}'
    command=[sys.executable,str(root/'construct.py'),'train','--out',str(folder),'--seed',str(seed),'--arm',arm]
    start=time.time()
    with (root/f'run-{seed}-{arm}.log').open('x') as log:
        child=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        for line in child.stdout:
            log.write(line);log.flush();print(f'{seed}/{arm} {line}',end='',flush=True)
        status=child.wait()
    records.append(dict(seed=seed,arm=arm,returncode=status,start_unix=start,end_unix=time.time()))
    (root/'replication-execution.json').write_text(json.dumps(records,indent=2)+'\n')
    if status:sys.exit(status)
