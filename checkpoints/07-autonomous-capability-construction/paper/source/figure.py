from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
cp=Path(__file__).resolve().parents[2]
s=json.loads((cp/"results/analysis.json").read_text())
arms=["intact","damaged","interface-only","random-replacement","guided-replacement"]
labels=["Intact","Damaged","Interface\nonly","Random +\ninterface","Guided +\ninterface"]
values=[s["results"][a]["successes"] for a in arms]
plt.rcParams.update({"font.size":11,"axes.spines.top":False,"axes.spines.right":False})
fig,ax=plt.subplots(figsize=(8,3.2))
bars=ax.bar(range(5),values,color=["#415466","#b85c54","#a9b7c5","#7f9cb2","#19796f"],width=.65)
for b,v in zip(bars,values):ax.text(b.get_x()+b.get_width()/2,v+4,f"{v}/300",ha="center",fontsize=11)
ax.set_ylim(0,330);ax.set_ylabel("Successful episode pairs");ax.set_xticks(range(5),labels)
ax.grid(axis="y",alpha=.15);ax.set_axisbelow(True)
fig.subplots_adjust(bottom=.23,left=.09,right=.99,top=.96)
fig.savefig(cp/"results/reconstruction.png",dpi=180)
fig.savefig(Path(__file__).parent/"reconstruction.png",dpi=180)
