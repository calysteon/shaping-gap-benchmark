"""Fresh complete experiment; no model download or network access required."""
from pathlib import Path
import argparse,json,platform,time
import numpy as np
from acquire import acquire
from validate_acquisition import validate
from transfer import run
from audit import audit

def reproduce(out):
    out.mkdir(parents=True,exist_ok=False)
    started=time.perf_counter();stages={}
    for name,fn in [('acquisition',lambda:acquire(out/'acquisition')),
                    ('magic-validation',lambda:validate(out/'acquisition',out/'magic-validation')),
                    ('transfer',lambda:run(out/'acquisition',out/'transfer')),
                    ('audit',lambda:audit(out/'acquisition',out/'transfer'))]:
        before=time.perf_counter();fn();stages[name]=time.perf_counter()-before
    a=json.loads((out/'acquisition/acquisition.json').read_text())
    t=json.loads((out/'transfer/results.json').read_text())
    v=json.loads((out/'magic-validation/results.json').read_text())
    result={'acquisition_word_basis_proposals':a['total_word_proposals'],
            'retained_library_bytes':a['retained_library_bytes'],
            'magic_validation_minimum_exact_success':v['minimum_exact_success'],
            'all_controls':t['summaries'],'audit_passed':True,'source_arrays_unchanged':t['source_arrays_unchanged']}
    (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    timing={'python':platform.python_version(),'numpy':np.__version__,'platform':platform.platform(),
            'stage_wall_seconds':stages,'total_wall_seconds':time.perf_counter()-started,
            'scope':'Includes fresh synthesis, source materialization, all five variants and audit; excludes original full-model extraction, packaging and PDF generation. Peak RSS is not measured.'}
    (out/'execution-ledger.json').write_text(json.dumps(timing,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
    reproduce(p.parse_args().out.resolve())
