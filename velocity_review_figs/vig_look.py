import sys, os, numpy as np, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0,'/Users/marla.geha/claude-projects/dmoster'); sys.path.insert(0,'/Users/marla.geha/claude-projects')
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import scipy.ndimage as nd
from astropy.io import fits
from dmost import dmost_utils as du
mk=sys.argv[1]; names=sys.argv[2:]; j=0
P=f'/Users/marla.geha/data_pypeit_v1.9/{mk}/'
s,m=du.read_dmost(P+f'dmost/dmost_{mk}.fits'); h=fits.open(P+'Science/'+m['spec1d_filename'][j])
# REFERENCE SKY: MEDIAN OF SKY/EXPTIME OVER UNVIGNETTED SLITS (central xpos on the middle detectors), ON A COMMON GRID
grid=np.arange(6200,9700,1.0); refs=[]
for i in range(len(s)):
    d=s['det'][i,j]; d=d.decode() if isinstance(d,bytes) else d
    if np.ma.is_masked(d) or d not in ('MSC02','MSC03','MSC06','MSC07'): continue
    try: w,f,iv,sky=du.load_spectrum(s[i],j,h)
    except Exception: continue
    w,sky=np.asarray(w,float),np.asarray(sky,float); o=np.argsort(w)
    refs.append(np.interp(grid,w[o],nd.median_filter(sky[o],51),left=np.nan,right=np.nan))
ref=np.nanmedian(np.array(refs),0); print(len(refs),'reference slits')
fig,axs=plt.subplots(len(names),1,figsize=(15,3.4*len(names)),constrained_layout=True)
for ax,nm in zip(np.atleast_1d(axs),names):
    ii=int(nm[1:]) if nm.startswith('#') else [k for k in range(len(s)) if str(s['objname'][k]).strip()==nm][0]; x=s[ii]
    w,f,iv,sky=du.load_spectrum(x,j,h); L=du.vignetting_limits(x,j,w); w,f,iv,sky=[np.asarray(z,float) for z in (w,f,iv,sky)]
    o=np.argsort(w); w,f,iv,sky=w[o],f[o],iv[o],sky[o]
    fs=nd.median_filter(f,51); sr=nd.median_filter(sky,51)/np.interp(w,grid,ref)
    mid=(w>w.min()+800)&(w<w.max()-800)
    ax.plot(w,f/np.nanmedian(fs[mid]),color='#c3c3c3',lw=0.4)
    ax.plot(w,fs/np.nanmedian(fs[mid]),color='#191919',lw=1.2,label='star flux (51-px median), normalized')
    ax.plot(w,sr/np.nanmedian(sr[mid]),color='#257de0',lw=1.2,label='sky / median sky of central-detector slits')
    for v in (w[L].min(),w[L].max()): ax.axvline(v,color='#f47230',lw=1.3,ls='--')
    ax.axhline(1,color='0.7',lw=0.6); ax.set_ylim(0,1.6); ax.set_xlim(w.min()-20,w.max()+20)
    d=x['det'][j]; d=d.decode() if isinstance(d,bytes) else d
    ax.set_title(f"{mk} {nm}  {d}  xpos {x['spat_pixpos'][j]:.0f}   orange dashed: current vignetting limits",loc='left',fontsize=10)
    ax.legend(fontsize=8,frameon=False,loc='lower center')
fig.savefig(f'/Users/marla.geha/claude-projects/dmoster/velocity_review_figs/vig_{mk}_'+'_'.join(names)+'.png',dpi=85)
