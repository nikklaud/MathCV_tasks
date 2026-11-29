"""Static explanatory diagrams. Run with python diagrams.py."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
O=Path(__file__).resolve().parent/'figures'; O.mkdir(exist_ok=True)
def diagram(name,nodes,edges,size=(10,3)):
    fig,ax=plt.subplots(figsize=size); ax.set_xlim(0,10); ax.set_ylim(0,3); ax.axis('off')
    for x,y,w,h,label in nodes:
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.06',facecolor='#e6eff7',edgecolor='#284e73',linewidth=1.4)); ax.text(x+w/2,y+h/2,label,ha='center',va='center',fontsize=10)
    for start,end in edges: ax.annotate('',xy=end,xytext=start,arrowprops={'arrowstyle':'->','lw':1.6,'color':'#284e73'})
    fig.tight_layout(); fig.savefig(O/(name+'.png'),dpi=160,bbox_inches='tight'); plt.close(fig)
diagram('14_unet',[(.1,1.9,1.5,.7,'Input\n3×64×64'),(2,1.9,1.6,.7,'Encoder\n8×64×64'),(4.2,.35,1.6,.7,'Bottleneck\n16×32×32'),(6.3,1.9,1.6,.7,'Concat + decoder\n8×64×64'),(8.3,1.9,1.6,.7,'1×1 conv\n3×64×64')],[((1.6,2.25),(2,2.25)),((3.6,2.25),(6.3,2.25)),((2.8,1.9),(4.2,1.05)),((5.8,1.05),(6.9,1.9)),((7.9,2.25),(8.3,2.25))])
diagram('15_pipeline',[(.1,1.05,1.65,.8,'Capture\nRGB'),(2.1,1.05,1.65,.8,'Preprocess\nresize / norm'),(4.2,1.05,1.65,.8,'Inference\nlogits'),(6.3,1.05,1.65,.8,'Postprocess\nargmax / mask'),(8.3,1.05,1.55,.8,'Output\nGUI / API')],[((1.75,1.45),(2.1,1.45)),((3.75,1.45),(4.2,1.45)),((5.85,1.45),(6.3,1.45)),((7.95,1.45),(8.3,1.45))])
diagram('16_maskrcnn',[(.1,1.8,1.5,.7,'Input RGB'),(2,1.8,1.6,.7,'Backbone\n+ FPN'),(4,1.8,1.6,.7,'RPN + proposals'),(6,1.8,1.6,.7,'RoIAlign'),(8.2,1.8,1.65,.7,'Class / box'),(8.2,.4,1.65,.7,'Mask head')],[((1.6,2.15),(2,2.15)),((3.6,2.15),(4,2.15)),((5.6,2.15),(6,2.15)),((7.6,2.15),(8.2,2.15)),((7.6,1.95),(8.2,1.0))])
