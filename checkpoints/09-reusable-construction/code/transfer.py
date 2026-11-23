from pathlib import Path
import argparse
import copy
import json
import shutil
import numpy as np
from construction import Constructor
from source_inputs import load_bank,native_maps,sha,BANKS
from programs import compile_goals,one_port_requirements
from ghz import PROMISE,circuit,projector_probabilities,winning,reproduce_reference,serial_matrix

HERE=Path(__file__).resolve().parent
VARIANTS=['retained','remove_anticommuting','remove_commuting','reset_per_program','empty_start_continual']


def write(path,value):path.write_text(json.dumps(value,indent=2)+'\n')


def run(acquisition,out):
    out.mkdir(parents=True,exist_ok=False);(out/'source').mkdir();(out/'traces').mkdir()
    for name in ['transfer.py','ghz.py','programs.py','construction.py','source_inputs.py','experiment-plan.json']:
        shutil.copy2(HERE/name,out/'source'/name)
    seal=json.loads((acquisition/'library-seal.json').read_text())
    for name,digest in seal['files_sha256'].items():assert sha(acquisition/name)==digest,name
    library=json.loads((acquisition/'library.json').read_text())['rules']
    config=json.loads((HERE/'experiment-plan.json').read_text())['planned_config']
    # Complete independent literature reference before source transfer evaluation.
    reference=reproduce_reference(np.random.default_rng(config['reference_sample_seed']),config['samples_per_promised_input'])
    write(out/'ghz-reference.json',reference)
    rng=np.random.default_rng(config['transfer_sample_seed'])
    records=[];geometry={};provenance=[];failures=[];continual={}
    for trial in range(config['transfer_trials']):
        source_maps=[];sources=[]
        for party in range(3):
            name=config['transfer_banks'][(trial+2*party)%len(config['transfer_banks'])]
            bank,identity=load_bank(name)
            maps,meta=native_maps(bank,2,config['transfer_stimulus_seed_start']+trial*3+party,count=2)
            source_maps.append(maps);sources.append(identity)
            for key in ['port','stimuli']:geometry[f't{trial}_p{party}_{key}']=meta[key]
            geometry[f't{trial}_p{party}_maps']=maps
            provenance.append({'trial':trial,'party':party,'source':identity,'dimension':2,
                               'source_contexts':2,'native_gate_evaluations':meta['native_gate_evaluations'],
                               'stimulus_seed':meta['seed']})
        for variant in VARIANTS:
            available=copy.deepcopy(library)
            if variant=='remove_anticommuting':available.pop('-1')
            if variant=='remove_commuting':available.pop('1')
            if variant=='reset_per_program':available={}
            if variant=='empty_start_continual':available=copy.deepcopy(continual)
            engine=Constructor(available,config['discovery_proposal_budget_per_program'])
            pairs=[];programs=[]
            try:
                for party,maps in enumerate(source_maps):
                    values,program=compile_goals(maps,one_port_requirements(),engine)
                    pairs.append(values);programs.append({'party':party,'source':sources[party],'generated_program':program})
                if variant=='empty_start_continual':continual=copy.deepcopy(engine.library)
            except ValueError as error:
                failures.append({'trial':trial,'variant':variant,'error':str(error)});continue
            cases=[]
            for inputs in PROMISE:
                probability,trace,state=circuit(pairs,inputs)
                independent=projector_probabilities(pairs,inputs)
                difference=float(np.max(abs(probability-independent)))
                assert difference<1e-8 and abs(probability.sum()-1)<1e-8
                valid=np.array([winning(inputs,i) for i in range(8)])
                counts=rng.multinomial(config['samples_per_promised_input'],probability/probability.sum())
                name=f'{variant}-trial{trial}-input'+''.join(map(str,inputs))+'.json'
                write(out/'traces'/name,{'trial':trial,'variant':variant,'inputs':inputs,'events':trace,
                       'final_probabilities':probability.tolist(),'sample_counts':counts.tolist()})
                cases.append({'inputs':inputs,'exact_success':float(probability[valid].sum()),
                      'sampled_wins':int(counts[valid].sum()),'samples':int(counts.sum()),
                      'independent_probability_error':difference,'trace':name})
            records.append({'trial':trial,'variant':variant,'source_programs':programs,
                  'compiled_operators':[{k:serial_matrix(v) for k,v in pair.items()} for pair in pairs],
                  'rule_events':engine.events,'word_proposals':engine.proposals,
                  'discovered_rules':sum(e['event']=='discover' for e in engine.events),
                  'reused_rules':sum(e['event']=='reuse' for e in engine.events),
                  'newly_discovered_rule_ids':[e['rule_id'] for e in engine.events if e['event']=='discover'],
                  'cases':cases,'minimum_exact_success':min(c['exact_success'] for c in cases),
                  'wins':sum(c['sampled_wins'] for c in cases),'samples':sum(c['samples'] for c in cases),
                  'supplied_protocol':'Three-party GHZ wiring and relation specifications; not source-specific X/Z expressions'})
        print(json.dumps({'trial':trial,'finished_program_variants':len(records),
                         'retained_discoveries':sum(r['discovered_rules'] for r in records if r['variant']=='retained')}),flush=True)
    np.savez_compressed(out/'source-geometry.npz',**geometry)
    write(out/'source-provenance.json',provenance)
    summaries={}
    for variant in VARIANTS:
        rr=[r for r in records if r['variant']==variant]
        summaries[variant]={'programs':len(rr),'wins':sum(r['wins'] for r in rr),'samples':sum(r['samples'] for r in rr),
             'minimum_exact_success':min((r['minimum_exact_success'] for r in rr),default=0),
             'discovery_events':sum(r['discovered_rules'] for r in rr),'discovery_word_proposals':sum(r['word_proposals'] for r in rr),
             'reused_rule_invocations':sum(r['reused_rules'] for r in rr)}
    for item in provenance:assert sha(BANKS/item['source']['asset_file'])==item['source']['file_sha256']
    for name,digest in seal['files_sha256'].items():assert sha(acquisition/name)==digest
    write(out/'results.json',{'plan_id':'CONSTRUCTION-RULE-TRANSFER-001','summaries':summaries,'records':records,'failures':failures,
            'acquisition_library_sha256':sha(acquisition/'library.json'),'library_seal_sha256':sha(acquisition/'library-seal.json'),
            'acquisition_directory_name':acquisition.name,'source_arrays_unchanged':True,'quantum_hardware':False,
            'unique_native_source_gate_evaluations':sum(p['native_gate_evaluations'] for p in provenance),
            'role':'Transfer of a synthesized relation constructor into a supplied three-party protocol topology',
            'source_sha256':{f.name:sha(f) for f in (out/'source').iterdir()},
            'lifecycle_qualification':'Reset/removal controls may rediscover and succeed. Empty-start continual pays discovery once and retains it; no automatic net-compounding claim. Acquisition learning cost remains separate and included in report.'})
    write(out/'run-seal.json',{'files_sha256':{str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file() and p.name!='run-seal.json'}})
    print(json.dumps(summaries,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--acquisition',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();run(a.acquisition.resolve(),a.out.resolve())
