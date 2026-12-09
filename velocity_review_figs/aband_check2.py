import sys, numpy as np, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0,'/Users/marla.geha/claude-projects/dmoster')
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from astropy.io import fits
from dmost import dmost_utils as du
P='/Users/marla.geha/data_pypeit_v1.9/'
cases=[('511TrS',0,-20.0,0),('511TrS',0,-20.0,1),('511TrS',1,2.5,0),('Peg3-1',3,-144.2,0),('Peg3-1',3,-144.2,1),('Peg3-1',2,0,0),('psiim1B',1,157.0,0),('psiim1B',1,157.0,1),('psiim1B',0,0,0)]
fig,axs=plt.subplots(len(cases),1,figsize=(13,2.0*len(cases)),constrained_layout=True)
for ax,(mk,e,sh,rank) in zip(axs,cases):
    s,m=du.read_dmost(P+mk+'/dmost/dmost_'+mk+'.fits'); h=fits.open(P+mk+'/Science/'+m['spec1d_filename'][e])
    sn=np.asarray(s['collate1d_SN'],float); i=[k for k in np.argsort(-sn) if s['marz_flag'][k]<3 and 10<sn[k]<400][rank]
    w,f,iv,sky=du.load_spectrum(s[i],e,h); w,f,iv=map(lambda a: np.asarray(a,float),(w,f,iv)); q=(w>7300)&(w<7900)&(iv>0)
    ax.plot(w[q],f[q]/np.nanmedian(f[q]),color='#191919',lw=0.6)
    ax.axvline(7594,color='#257de0',lw=1); ax.axvline(7594+sh,color='#f47230',ls='--',lw=1)
    ax.set_title(f'{mk} exposure {e} ({m["spec1d_filename"][e][3:20]})  slit {s["objname"][i]}  S/N {s["collate1d_SN"][i]:.0f}   measured A-band shift {sh:+.1f} Å (orange); true A-band head 7594 Å (blue)',loc='left',fontsize=8.5)
    ax.set_xlim(7300,7900); ax.set_ylim(0,1.6); ax.spines[['top','right']].set_visible(False)
fig.savefig('/Users/marla.geha/claude-projects/dmoster/velocity_review_figs/aband_check2.png',dpi=80)
