import sys, numpy as np, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0,'/Users/marla.geha/claude-projects/dmoster')
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from astropy.io import fits
from dmost import dmost_utils as du
P='/Users/marla.geha/data_pypeit_v1.9/5897l1/'
s,m=du.read_dmost(P+'dmost/dmost_5897l1.fits')
fig,axs=plt.subplots(4,3,figsize=(17,11),constrained_layout=True,gridspec_kw=dict(width_ratios=[2.2,1,1]))
for row,i in enumerate([0,4,10,35]):
    h=fits.open(P+'collate1d_flex/'+s['collate1d_filename'][i]); w,f,iv,sn=du.load_coadd_collate1d(s[i],h)
    w,f,iv=map(np.asarray,(w,f,iv)); g=iv>0
    for c,(a,b) in enumerate([(w.min(),w.max()),(8460,8700),(6520,6620)]):
        ax=axs[row,c]; q=(w>a)&(w<b)
        ax.plot(w[q],np.where(g[q],f[q],np.nan),color='#191919',lw=0.5)
        for L in ([8498.02,8542.09,8662.14] if c==1 else [6562.8] if c==2 else []):
            for v,col,ls in [(101+12,'#257de0','-'),(s['chi2_v'][i] if False else 0,'#8a8a8a',':')]:
                ax.axvline(L*(1+v/2.998e5),color=col,ls=ls,lw=1)
        if c==0: ax.set_title(f"5897l1 slit {i} {s['objname'][i]}  S/N {s['collate1d_SN'][i]:.0f}   collate1d coadd (unsmoothed)",loc='left',fontsize=9)
        else: ax.set_title('blue: rest lines at NGC 5897 (+101 km/s helio); dotted: rest wavelength' if c==1 and row==0 else '',loc='left',fontsize=8)
        ax.set_xlim(a,b); ax.spines[['top','right']].set_visible(False)
fig.savefig('/Users/marla.geha/claude-projects/dmoster/velocity_review_figs/n5897l1_spectra.png',dpi=85)
