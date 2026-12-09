import sys, pickle, numpy as np, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0,'/Users/marla.geha/claude-projects/dmoster')
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from astropy.io import fits
from dmost import dmost_utils as du
P='/Users/marla.geha/data_pypeit_v1.9/'
R=pickle.load(open('negflux_rows.pkl','rb'))
T=sorted([r for r in R if np.isfinite(r['med']) and r['med']<=0 and r['serendip']<=0],key=lambda r:-r['sn'])
print(len(T),'negative-flux targets')
CAT=[8498.02,8542.09,8662.14]
for part,chunk in enumerate([T[:18],T[18:]]):
    fig,axs=plt.subplots(len(chunk),2,figsize=(17,1.9*len(chunk)),constrained_layout=True,gridspec_kw=dict(width_ratios=[2.3,1]))
    for row,r in enumerate(chunk):
        s,m=du.read_dmost(P+r['mask']+'/dmost/dmost_'+r['mask']+'.fits'); obj=s[r['slit']]
        h=fits.open(P+r['mask']+'/collate1d_flex/'+obj['collate1d_filename']); w,f,iv,sn=du.load_coadd_collate1d(obj,h)
        lim=du.vignetting_limits(obj,0,w); w,f,iv=np.asarray(w)[lim],np.asarray(f)[lim],np.asarray(iv)[lim]; g=iv>0
        vobs=r['v']-np.mean(m['vhelio']) if r['v']>-998 else None
        lo,hi=np.percentile(f[g],[1,99])
        for c,(a,b) in enumerate([(w.min(),w.max()),(8470,8690)]):
            ax=axs[row,c]; q=(w>=a)&(w<=b)
            ax.plot(w[q],np.where(g[q],f[q],np.nan),color='#191919',lw=0.4); ax.axhline(0,color='#8a8a8a',lw=0.6,ls=':')
            if c==1 and vobs is not None:
                for L in CAT: ax.axvline(L*(1+vobs/2.998e5),color='#257de0',lw=0.9)
            ax.set_xlim(a,b); ax.set_ylim(lo-0.1*(hi-lo),hi+0.1*(hi-lo)); ax.spines[['top','right']].set_visible(False); ax.tick_params(labelsize=7)
        vtxt=f"v = {r['v']:.1f} ± {r['verr']:.1f}" if r['v']>-998 else 'no velocity'
        axs[row,0].set_title(f"{r['mask']}  {r['obj']}   S/N {r['sn']:.1f}   median flux {r['med']:.1f}   production {vtxt} (Teff {r['teff']:.0f})",loc='left',fontsize=8)
        axs[row,1].set_title('Ca triplet' + (' (blue: production velocity)' if vobs is not None else ''),loc='left',fontsize=7.5)
    out=f'/Users/marla.geha/claude-projects/dmoster/velocity_review_figs/negflux_targets_{part+1}.png'; fig.savefig(out,dpi=72); print(out)
