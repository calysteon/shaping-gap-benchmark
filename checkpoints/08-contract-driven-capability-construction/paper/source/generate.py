"""Generate paper tables/figure solely from retained experimental records."""
from pathlib import Path
import json,shutil
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
ART=ROOT.parents[1];OUT=ART;SRC=ROOT

def table(headers,rows):
    return '\\begin{tabular}{l'+('r'*(len(headers)-1))+'}\n\\toprule\n'+' & '.join(headers)+' \\\\\n\\midrule\n'+'\n'.join(' & '.join(map(str,row))+' \\\\' for row in rows)+'\n\\bottomrule\n\\end{tabular}\n'

def main():
    SRC.mkdir(parents=True,exist_ok=True)
    d=json.loads((OUT/'results.json').read_text());runs=d['runs']
    rows=[]
    for label,arm,key in [('Initial','joint','initial_successes'),('Interface acquisition','interface','retained_successes'),('Joint construction','joint','retained_successes')]:
        vals=[r[key] for r in runs if r['arm']==arm];rows.append([label]+[f'{v}/100' for v in vals]+[f'{sum(vals)}/300'])
    (SRC/'outcomes-table.tex').write_text(table(['Runtime','81','82','83','Total'],rows))
    rows=[]
    for name,key in [('Retained',None),('Original bindings','initial_bindings'),('Original input interface','initial_input_interface'),
                     ('Original output interface','initial_output_interface'),('Zero native outputs','zero_source'),('Zero standardized pixels','blank_pixels')]:
        vals=[]
        for r in runs:
            if key is None:vals.append(r['retained_successes'])
            else:
                f=ART/'verification'/f'seed{r["seed"]}-{r["arm"]}'/f'{key}.json'
                vals.append(sum(x['kill'] for x in json.loads(f.read_text())['episodes']))
        rows.append([name]+vals)
    (SRC/'interventions-table.tex').write_text('\\begin{table}[ht]\n\\centering\\small\n'+table(['Intervention','J81','I81','J82','I82','J83','I83'],rows)+'\\caption{Post-acquisition interventions: successful episodes out of 100. J denotes joint construction; I denotes interface acquisition. No refitting or retention changes follow these outcomes.}\n\\end{table}\n')
    rows=[]
    for r in runs:
        c=r['cost'];rows.append([f'{r["seed"]}/{"joint" if r["arm"]=="joint" else "interface"}',f'{c["development_requested_tics"]:,}',
              f'{c["wall_seconds"]:.2f}',f'{c["process_peak_rss"]/1024**2:.2f}',f'{c["accepted_rebindings"]}/{c["proposals"]}'])
    (SRC/'costs-table.tex').write_text('\\begin{table}[ht]\n\\centering\\small\n'+table(['Run','Development ticks','Seconds','RSS MiB','Accepted/tried'],rows)+'\\caption{Original complete acquisition costs, including failed proposals. Common continuous acquisition is 655,360 requested ticks per row, plus 4,096 calibration ticks. RSS covers only the Python process.}\n\\end{table}\n')
    text=f'''\\newcommand{{\\InitialTotal}}{{{d['initial_successes']}}}
\\newcommand{{\\JointTotal}}{{{d['joint_successes']}}}
\\newcommand{{\\InterfaceTotal}}{{{d['interface_successes']}}}
\\newcommand{{\\ResultsInterpretation}}{{All six acquired controllers exceed the 80\\% quality contract. Joint construction reaches 99, 97 and 99 successes; interface acquisition reaches 100, 95 and 100. Both total 295/300. Thus this study observes first acquisition in both arms, with no aggregate success advantage from discrete rebinding. The stricter prospective initial-failure condition is missed by seed 82: its initial controller succeeds 33/100 times, above the 30/100 bound. Seeds 81 and 83 satisfy that bound. We report this failure without changing the protocol.}}
'''
    fresh=OUT/'fresh-acquisition-verification.json'
    if fresh.exists():
        v=json.loads(fresh.read_text());assert v['all_retained_arrays_exact'] and v['terminal_records_exact']
        text+='\\newcommand{\\FreshVerification}{A complete fresh acquisition from the portable compiled bank reproduces all retained arrays, all eight binding-selection decisions and all 200 initial/retained terminal episode records exactly.}\n'
    else:text+='\\newcommand{\\FreshVerification}{}\n'
    (SRC/'numbers.tex').write_text(text)
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    fig,axes=plt.subplots(1,3,figsize=(7,2.35),sharey=True,layout='constrained')
    for ax,seed in zip(axes,[81,82,83]):
        for arm,color,label in [('joint','#126d69','Joint'),('interface','#68798c','Interface')]:
            folder=ART/'data'/f'seed{seed}-{arm}'
            init=json.loads((folder/'initial-development.json').read_text())['kill_rate']
            logs=[json.loads(line) for line in (folder/'training.jsonl').read_text().splitlines()]
            logs=[r for r in logs if 'development_kill_rate'in r]
            ax.plot([0]+[r['acquisition_tics']/1000 for r in logs],[init*100]+[r['development_kill_rate']*100 for r in logs],
                    color=color,label=label,linewidth=1.5,alpha=.9)
        ax.axhline(80,color='#aa8050',linestyle='--',linewidth=.9);ax.set_title(f'Initialization {seed}')
        ax.set_ylim(0,105);ax.set_xlim(0,660);ax.set_xticks([0,300,600]);ax.grid(alpha=.13)
        ax.set_xlabel('Acquisition ticks (thousands)')
    axes[0].set_ylabel('Development success (%)');axes[-1].legend(loc='lower right',frameon=False)
    fig.savefig(SRC/'acquisition.pdf');fig.savefig(OUT/'acquisition.png',dpi=180);plt.close(fig)
    print(SRC)

if __name__=='__main__':main()
