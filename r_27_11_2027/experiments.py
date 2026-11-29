"""Reproducible CSE5382 demos. Python 3.10+, numpy, scipy, matplotlib, torch.
Run: python experiments.py --device cpu  (or --device cuda)
All data are synthetic; timings depend on machine. No downloads.
"""
import argparse, json, time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
import torch
from torch import nn
import torch.nn.functional as F

OUT = Path(__file__).resolve().parent / 'figures'
OUT.mkdir(exist_ok=True)

def save(fig, name):
    fig.tight_layout(); fig.savefig(OUT / (name+'.png'), dpi=160, bbox_inches='tight'); plt.close(fig)

def panels(items, name, ncols=3):
    fig, axs = plt.subplots(1, ncols, figsize=(3.4*ncols,3.1), squeeze=False)
    for ax, (a,title,cmap) in zip(axs.flat, items):
        ax.imshow(a,cmap=cmap,interpolation='nearest'); ax.set_title(title, fontsize=11); ax.axis('off')
    save(fig,name)

def data(n, seed, noise=.09):
    rng=np.random.default_rng(seed); yy,xx=np.mgrid[:64,:64]; xs=[]; ys=[]; ids=[]
    for _ in range(n):
        im=rng.normal(.17,noise,(64,64,3)).astype('float32'); y=np.zeros((64,64),np.int64); inst=y.copy()
        for i in range(1,4):
            cx,cy=rng.integers(10,54,2); r=int(rng.integers(5,12)); cls=1 if i<3 else 2
            m=(xx-cx)**2+(yy-cy)**2<=r*r if cls==1 else (abs(xx-cx)<=r)&(abs(yy-cy)<=r)
            im[m]+=np.array([.62,.22,.12] if cls==1 else [.12,.55,.30]); y[m]=cls; inst[m]=i
        xs.append(np.clip(im,0,1)); ys.append(y); ids.append(inst)
    return np.array(xs),np.array(ys),np.array(ids)

class Block(nn.Sequential):
    def __init__(self,a,b):
        super().__init__(nn.Conv2d(a,b,3,padding=1),nn.ReLU(),nn.Conv2d(b,b,3,padding=1),nn.ReLU())

class TinyUNet(nn.Module):
    def __init__(self,skip=True):
        super().__init__(); self.skip=skip; self.enc=Block(3,8); self.mid=Block(8,16); self.dec=Block(24 if skip else 16,8); self.head=nn.Conv2d(8,3,1)
    def forward(self,x):
        e=self.enc(x); z=self.mid(F.max_pool2d(e,2)); u=F.interpolate(z,size=e.shape[-2:],mode='bilinear',align_corners=False)
        return self.head(self.dec(torch.cat([u,e],dim=1) if self.skip else u))

def miou(y,p):
    return float(np.mean([(np.logical_and(y==c,p==c).sum()/np.logical_or(y==c,p==c).sum()) for c in range(3) if np.logical_or(y==c,p==c).any()]))

def fit(x,y,xt,yt,device,skip,epochs):
    torch.manual_seed(1013); model=TinyUNet(skip).to(device); opt=torch.optim.Adam(model.parameters(),lr=.003); history=[]
    for ep in range(epochs):
        model.train(); losses=[]
        for idx in torch.randperm(len(x)).split(16):
            opt.zero_grad(); loss=F.cross_entropy(model(x[idx]),y[idx],weight=torch.tensor([0.3,1.,1.],device=device)); loss.backward(); opt.step(); losses.append(loss.item())
        model.eval()
        with torch.inference_mode(): p=model(xt).argmax(1).cpu().numpy()
        history.append([float(np.mean(losses)),miou(yt,p)])
    return model,p,np.array(history)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--device',default='cpu',choices=['cpu','cuda']); ap.add_argument('--epochs',type=int,default=16); args=ap.parse_args()
    if args.device=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    torch.set_num_threads(2); device=torch.device(args.device)
    x,y,ids=data(96,1013); xt,yt,it=data(24,2026); img,mask,inst=xt[0],yt[0],it[0]
    # 1: semantic vs instance
    panels([(img,'Вход RGB',None),(mask,'Классы: 0, 1, 2','viridis'),(inst,'Экземпляры: ID 1–3','tab10')],'01_masks')
    # 2: coarse grids vs full spatial resolution
    small=F.interpolate(torch.tensor((mask==1).astype('float32'))[None,None],size=(8,8),mode='area')
    up=F.interpolate(small,size=(64,64),mode='bilinear',align_corners=False)[0,0].numpy()
    panels([(mask==1,'Эталон класса 1','gray'),(small[0,0],'8 × 8: усреднение','gray'),(up>.5,'64 × 64: порог 0.5','gray')],'02_fcn')
    # 3: convolution feature maps
    from filter_demo import filter_demo
    filter_demo(img.mean(2))
    # 4: train two encoder-decoders on separate test set
    ten=lambda a:torch.from_numpy(a.transpose(0,3,1,2)).to(device)
    xx,yy,tx=ten(x),torch.from_numpy(y).to(device),ten(xt)
    model,p,h=fit(xx,yy,tx,yt,device,True,args.epochs)
    base,b,bh=fit(xx,yy,tx,yt,device,False,args.epochs)
    fig,ax=plt.subplots(1,2,figsize=(10,3.3)); ep=np.arange(1,len(h)+1)
    for a,i,label in [(ax[0],0,'Train cross-entropy'),(ax[1],1,'Held-out mIoU')]:
        a.plot(ep,h[:,i],marker='o',label='Skip'); a.plot(ep,bh[:,i],marker='s',label='No skip'); a.set(xlabel='Эпоха',ylabel=label); a.grid(alpha=.25); a.legend()
    save(fig,'04_learning')
    panels([(img,'Вход',None),(mask,'Эталон','viridis'),(b[0],'Без skip','viridis'),(p[0],'U-Net со skip','viridis')],'05_predictions',4)
    # 5: metrics and spatial error
    gt=mask==1; pred=p[0]==1; err=np.zeros_like(mask); err[gt&pred]=1; err[~gt&pred]=2; err[gt&~pred]=3
    tp=int((gt&pred).sum()); fp=int((~gt&pred).sum()); fn=int((gt&~pred).sum()); den=tp+fp+fn
    iou=tp/den if den else None; dice=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None
    panels([(gt,'GT: класс 1','gray'),(pred,'Prediction','gray'),(err,'0 TN / 1 TP / 2 FP / 3 FN','viridis')],'06_errors')
    # 6: connected components baseline (not Mask R-CNN)
    demo=np.zeros((64,64),bool); Y,X=np.mgrid[:64,:64]; demo|=(X-23)**2+(Y-32)**2<14**2; demo|=(X-41)**2+(Y-32)**2<14**2
    cc,num=ndi.label(demo); truth=np.zeros_like(cc); truth[(X-23)**2+(Y-32)**2<14**2]=1; truth[(X-41)**2+(Y-32)**2<14**2]=2
    panels([(demo,'Соприкасающиеся объекты','gray'),(cc,f'Connected components: {num}','tab10'),(truth,'Эталон: 2 экземпляра','tab10')],'07_instances')
    # 7: fractional sampling in a feature map, simplified ROIAlign sampling
    fmap=torch.arange(16,dtype=torch.float32).reshape(1,1,4,4)
    pts=torch.tensor([[[[1.25,1.75]]]]) # x,y in pixel units
    sample=F.grid_sample(fmap,pts*2/3-1,align_corners=True).item()
    fig,ax=plt.subplots(figsize=(5,4)); ax.imshow(fmap[0,0],cmap='Blues');
    for j in range(4):
        for i in range(4): ax.text(i,j,str(j*4+i),ha='center',va='center',color='black' if j<2 else 'white')
    ax.scatter([1.25],[1.75],s=130,marker='x',color='red'); ax.set_title(f'Bilinear sample (1.25, 1.75) = {sample:.2f}'); ax.set_xticks(range(4)); ax.set_yticks(range(4)); save(fig,'08_roi')
    # 8: Roofline theoretical, not measured
    I=np.logspace(-1,3,200); B=100; peak=10000
    fig,ax=plt.subplots(figsize=(7,3.5)); ax.loglog(I,np.minimum(B*I,peak)); ax.axvline(peak/B,ls='--'); ax.set(xlabel='Arithmetic intensity (FLOP/byte)',ylabel='Bound (GFLOP/s)',title='Roofline: illustrative 100 GB/s, 10 TFLOP/s'); ax.grid(True,which='both',alpha=.25); save(fig,'09_roofline')
    # 9: per-tensor symmetric quantization (simulation)
    w=np.linspace(-1.5,1.5,257); scale=np.max(abs(w))/127; q=np.clip(np.rint(w/scale),-127,127).astype(np.int8); wq=q.astype(float)*scale
    fig,ax=plt.subplots(1,2,figsize=(10,3.2)); dense=np.linspace(-.08,.08,2001); ax[0].plot(dense,np.rint(dense/scale)*scale); ax[0].set(xlim=(-.08,.08),ylim=(-.08,.08),xlabel='FP value',ylabel='Dequantized',title='INT8 staircase (zoom)'); ax[1].hist(wq-w,bins=21); ax[1].set(xlabel='Error',ylabel='Count',title='Quantization error'); save(fig,'10_quant')
    # 10: Conv+BN fusion exact in eval mode
    torch.manual_seed(42); conv=nn.Conv2d(3,8,3,padding=1).eval(); bn=nn.BatchNorm2d(8).eval(); bn.running_mean.copy_(torch.linspace(-.2,.2,8)); bn.running_var.copy_(torch.linspace(.5,1.5,8)); inp=torch.from_numpy(img.transpose(2,0,1))[None]
    fused=torch.nn.utils.fusion.fuse_conv_bn_eval(conv,bn); a=bn(conv(inp)).detach(); z=fused(inp).detach(); delta=float((a-z).abs().max())
    panels([(a[0,0],'Conv → BN','viridis'),(z[0,0],'Fused Conv','viridis'),((a-z)[0,0].abs(),'Absolute error','magma')],'11_fusion')
    # 11: measured latency, same weights and inputs, batch 1
    def benchmark(m, inp, n=60):
        def sync():
            if inp.is_cuda: torch.cuda.synchronize()
        vals=[]; m.eval()
        with torch.inference_mode():
            for _ in range(10): m(inp)
            sync()
            for _ in range(n):
                t=time.perf_counter(); m(inp); sync(); vals.append((time.perf_counter()-t)*1000)
        return np.array(vals)
    seq=nn.Sequential(conv,bn).to(device); fused=fused.to(device); inp=inp.to(device)
    v1=benchmark(seq,inp); v2=benchmark(fused,inp); v3=benchmark(model,tx[:1])
    fig,ax=plt.subplots(figsize=(7,3.5)); ax.boxplot([v1,v2,v3],tick_labels=['Conv+BN','Fused Conv','Tiny U-Net']); ax.set(ylabel='Latency (ms)',title=f'Actual {device}: batch=1, 60 runs'); ax.grid(axis='y',alpha=.25); save(fig,'12_latency')
    # 12: distribution shift on synthetic images
    xd,yd,_=data(24,2026,noise=.28); td=ten(xd)
    with torch.inference_mode(): pd=model(td).argmax(1).cpu().numpy()
    panels([(xt[0],'Normal image',None),(p[0],'Normal prediction','viridis'),(xd[0],'Noisy image',None),(pd[0],'Noisy prediction','viridis')],'13_drift',4)
    results={'device':str(device),'torch':torch.__version__,'epochs':args.epochs,'skip_params':sum(t.numel() for t in model.parameters()),'no_skip_params':sum(t.numel() for t in base.parameters()),'skip_miou':miou(yt,p),'no_skip_miou':miou(yt,b),'noisy_miou':miou(yd,pd),'tp':tp,'fp':fp,'fn':fn,'iou':iou,'dice':dice,'roi_sample':sample,'quant_scale':float(scale),'quant_max_error':float(abs(wq-w).max()),'fuse_max_error':delta,'latency_ms':{name:{'p50':float(np.percentile(v,50)),'p95':float(np.percentile(v,95))} for name,v in [('conv_bn',v1),('fused',v2),('unet',v3)]}}
    (OUT/'results.json').write_text(json.dumps(results,indent=2),encoding='utf-8'); torch.save(model.state_dict(),OUT/'tiny_unet.pt'); print(json.dumps(results,indent=2))

if __name__=='__main__': main()
