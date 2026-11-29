"""Signed Sobel derivatives and common display scales, same original sample."""
import numpy as np
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
from experiments import data, OUT

def filter_demo(g):
    blur = ndi.gaussian_filter(g, sigma=2)
    gx = ndi.sobel(g, axis=1); gy = ndi.sobel(g, axis=0)
    m = np.hypot(gx, gy)
    ms = np.hypot(ndi.sobel(blur,axis=1), ndi.sobel(blur,axis=0))
    lim = max(np.abs(gx).max(), np.abs(gy).max(), 1e-9)
    ml = max(m.max(), ms.max(), 1e-9)
    fig, ax = plt.subplots(2,3,figsize=(10,6),layout='constrained')
    items = [(g,'Интенсивность','gray',0,1),(blur,'Gaussian σ=2','gray',0,1),
             (gx,'Sobel X: ∂I/∂x','coolwarm',-lim,lim),(gy,'Sobel Y: ∂I/∂y','coolwarm',-lim,lim),
             (m,'Модуль градиента','gray',0,ml),(ms,'Gaussian → модуль','gray',0,ml)]
    for a,(im,t,c,l,u) in zip(ax.flat,items):
        art=a.imshow(im,cmap=c,vmin=l,vmax=u,interpolation='nearest'); a.set_title(t,fontsize=12);a.axis('off')
        fig.colorbar(art,ax=a,shrink=.65,pad=.025)
    fig.savefig(OUT/'03_features.png',dpi=170);plt.close(fig)
if __name__=='__main__':
    filter_demo(data(24,2026)[0][0].mean(2))
