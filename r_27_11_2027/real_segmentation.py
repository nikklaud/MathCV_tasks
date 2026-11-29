"""Optional: pip install torchvision pillow; requires downloaded pretrained weights (internet on first run).
python real_segmentation.py image.jpg
"""
import sys
from pathlib import Path
import torch
from PIL import Image
import matplotlib.pyplot as plt
from torchvision.models.segmentation import fcn_resnet50, FCN_ResNet50_Weights
from torchvision.models.detection import maskrcnn_resnet50_fpn, MaskRCNN_ResNet50_FPN_Weights
from torchvision.transforms.functional import to_tensor
from torchvision.utils import draw_segmentation_masks
im=Image.open(sys.argv[1]).convert('RGB'); device='cuda' if torch.cuda.is_available() else 'cpu'
w=FCN_ResNet50_Weights.DEFAULT; fcn=fcn_resnet50(weights=w).eval().to(device)
x=w.transforms()(im).unsqueeze(0).to(device)
with torch.inference_mode(): logits=fcn(x)['out']; labels=logits.argmax(1)[0].cpu()
print('FCN categories:',[w.meta['categories'][i] for i in labels.unique().tolist()])
w2=MaskRCNN_ResNet50_FPN_Weights.DEFAULT; model=maskrcnn_resnet50_fpn(weights=w2).eval().to(device)
with torch.inference_mode(): out=model([to_tensor(im).to(device)])[0]
keep=out['scores']>.7; masks=out['masks'][keep,0].cpu()>.5; img=(to_tensor(im)*255).byte()
overlay=draw_segmentation_masks(img,masks,alpha=.55) if len(masks) else img
fig,ax=plt.subplots(1,3,figsize=(12,4)); ax[0].imshow(im); ax[1].imshow(labels,cmap='tab20'); ax[2].imshow(overlay.permute(1,2,0));
for a,t in zip(ax,['RGB','FCN semantic','Mask R-CNN instances']): a.set_title(t); a.axis('off')
fig.tight_layout(); fig.savefig(Path(__file__).resolve().parent/'figures'/'real_segmentation.png',dpi=150)
