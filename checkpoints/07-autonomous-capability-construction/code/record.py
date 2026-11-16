"""Record the first six test seeds in order, without selecting highlights."""
from pathlib import Path
import argparse,json
import numpy as np
import imageio.v2 as imageio
from PIL import Image,ImageDraw,ImageFont
from core import Bank,Policy
from doom import Environment,observe,dump

def font(size):
    path='/System/Library/Fonts/Supplemental/Arial.ttf'
    return ImageFont.truetype(path,size) if Path(path).exists() else ImageFont.load_default()

def main(args):
    root=Path(args.parent);repair=Path(args.repair);out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    full=Bank(dict(np.load(root/'bank.npz')));survivors=Bank(dict(np.load(repair/'surviving-bank.npz')))
    scaler=dict(np.load(root/'pixels.npz'))
    names=['intact','damaged','guided-replacement']
    policies=[Policy.load(root/'intact.npz',full),Policy.load(repair/'damaged.npz',survivors),Policy.load(repair/'guided-replacement.npz',survivors)]
    envs=[Environment() for _ in names];episodes=[];writer=imageio.get_writer(str(out/'doom-lesion-recovery.mp4'),fps=35/4,macro_block_size=1,codec='libx264')
    preview_saved=False
    for seed in range(900000,900006):
        images=[e.reset(seed) for e in envs];last=images.copy();finished=[False]*3;infos=[None]*3;step=0
        while not all(finished):
            canvas=Image.new('RGB',(960,328),(18,22,28));draw=ImageDraw.Draw(canvas)
            for i,(e,p) in enumerate(zip(envs,policies)):
                if not finished[i]:
                    last[i]=images[i]
                    prob,_=p.forward(observe(images[i],scaler));a=int(np.argmax(prob[0]))
                    images[i],r,finished[i],infos[i]=e.step(a)
                canvas.paste(Image.fromarray(last[i]).resize((320,240),Image.Resampling.NEAREST),(i*320,48))
                draw.text((i*320+10,10),names[i].replace('-',' ').upper(),font=font(20),fill='white')
                text=('KILL' if infos[i]['kill'] else 'TIMEOUT') if finished[i] else f"playing: {infos[i]['tics']} requested tics"
                draw.text((i*320+10,296),text,font=font(17),fill=(95,225,150) if finished[i] and infos[i]['kill'] else 'white')
            draw.text((690,303),f'seed {seed}',font=font(15),fill=(150,170,190))
            writer.append_data(np.array(canvas));step+=1
            if not preview_saved and step==18:
                canvas.save(out/'gameplay-preview.png');preview_saved=True
        for _ in range(8):writer.append_data(np.array(canvas))
        episodes.append(dict(seed=seed,controllers={n:r for n,r in zip(names,infos)}))
    writer.close()
    for e in envs:e.close()
    dump(out/'recording.json',dict(selection='First six terminal test seeds in order; all episodes shown, not selected successes',episodes=episodes))
    print(json.dumps(dict(video=str(out/'doom-lesion-recovery.mp4'),episodes=len(episodes))))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--parent',required=True);p.add_argument('--repair',required=True);p.add_argument('--out',required=True)
    main(p.parse_args())
