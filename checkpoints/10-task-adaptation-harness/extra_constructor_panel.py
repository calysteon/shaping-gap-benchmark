"""Read-only new inputs, separate from the development pilot's terminal panel."""
from pathlib import Path
import json
from shaping_harness.core import evaluate
from shaping_harness.operator_task import InterferenceTask
from shaping_harness.operator_learner import InterferenceLearner
from shaping_harness.io import sha,write_json

ROOT=Path(__file__).resolve().parent
def main():
    root=ROOT/'runs/operator-primary-v1';plan=ROOT/'EXTRA-PANEL-PLAN.json'
    if plan.exists():raise FileExistsError('Additional panel already planned; do not silently rerun/replace it')
    write_json(plan,{'role':'New read-only panel after deployment is frozen; primary panel was also used by development pilot',
                    'seed_start':7920000,'episodes':60,'no_learning_or_selection':True})
    seal=json.loads((root/'adaptation-seal.json').read_text())
    for name,digest in seal['files_sha256'].items():assert sha(root/name)==digest
    records=[]
    for snapshot in map(json.loads,(root/'snapshots.jsonl').read_text().splitlines()):
        learner=InterferenceLearner.load(root/snapshot['path']);result=evaluate(InterferenceTask,learner,range(7920000,7920060))
        records.append({'update':snapshot['update'],'work_steps':snapshot['work_steps'],'result':result})
    write_json(root/'extra-panel.json',{'protocol':json.loads(plan.read_text()),'records':records,'adaptation_seal_sha256':sha(root/'adaptation-seal.json')})
    print(json.dumps([(r['update'],r['result']['successes']) for r in records]))

if __name__=='__main__':main()
