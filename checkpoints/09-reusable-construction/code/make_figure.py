"""Plot every control from a reproduced run; matplotlib is optional."""
from pathlib import Path
import argparse,json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def plot(run,out):
    data=json.loads((run/'transfer/results.json').read_text())['summaries']
    names=['retained','remove_anticommuting','remove_commuting','reset_per_program','empty_start_continual']
    labels=['Retained','Required rule\nremoved','Unused rule\nremoved','Reset each\nprogram','Empty-start\ncontinual']
    colors=['#137c78','#ad5c44','#8d9eaa','#ad5c44','#516ca3']
    fig,axes=plt.subplots(1,2,figsize=(10,3.6),layout='constrained')
    for ax,key,title in [(axes[0],'discovery_events','Rule discoveries during transfer'),
                         (axes[1],'wins','Simulated contract success')]:
        vals=[data[n][key] if key!='wins' else 100*data[n]['wins']/data[n]['samples'] for n in names]
        ax.bar(range(5),vals,color=colors,width=.66)
        ax.set_xticks(range(5),labels,fontsize=8);ax.set_title(title,fontsize=11)
        ax.spines[['top','right']].set_visible(False)
        ax.set_ylim(0,14 if key=='discovery_events' else 114)
        for i,v in enumerate(vals):ax.text(i,v+.3 if key=='discovery_events' else v+2,f'{v:g}'+('%' if key=='wins' else ''),ha='center',fontsize=10)
        ax.set_ylabel('Discoveries' if key=='discovery_events' else 'Success (%)')
    out.parent.mkdir(parents=True,exist_ok=True)
    for suffix in ['png','pdf','svg']:fig.savefig(out.with_suffix('.'+suffix),dpi=180)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();plot(a.run,a.out)
