import sys, os, glob, pickle, numpy as np, warnings; warnings.filterwarnings('ignore')
os.environ.setdefault('DEIMOS_RAW','/Users/marla.geha/Dropbox/DEIMOS/')
sys.path.insert(0,'/Users/marla.geha/claude-projects/dmoster'); sys.path.insert(0,'/Users/marla.geha/claude-projects')
sys.path.insert(0,'/private/tmp/claude-502/s/714113739337/scratchpad/vreview')
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import scipy.ndimage as nd
from b16_spectra_lib import load, model
OUT='/private/tmp/claude-502/s/714113739337/scratchpad/vreview/b16/'; FIG='/Users/marla.geha/claude-projects/dmoster/velocity_review_figs/'
res=pickle.load(open(OUT+'b16_eval.pkl','rb'))
s=[x for x in res if 5<=x['sn']<10]
hot=[x for x in s if x['tb']-x['tc']>900 and x['gr']>0.7]; cool=[x for x in s if x['tc']-x['tb']>900 and x['gr']<0.5]
print(f'S/N 5-10 refits: {len(s)}; hot template on red star: {len(hot)}; cool template on blue star: {len(cool)}')
rng=np.random.default_rng(int(sys.argv[1]) if len(sys.argv)>1 else 2)
pick=[('hot template, red color',x) for x in rng.choice(hot,min(4,len(hot)),replace=False)]+[('cool template, blue color',x) for x in rng.choice(cool,min(4,len(cool)),replace=False)]
CAT=[8498.0,8542.1,8662.1]
fig=plt.figure(figsize=(17,3.1*len(pick)),constrained_layout=True); gs=fig.add_gridspec(len(pick),3,width_ratios=[2.4,1.3,0.9])
for r,(kind,x) in enumerate(pick):
    w,f,iv,lp,tflux,obj=load(x); T=x['T']; npoly=5
    M=[(model(w,f,iv,lp,tflux,T['file'][k],T['v'][k],npoly),T['v'][k],col,lab,T['file'][k],T['chi2'][k]) for k,col,lab in [(x['b'],'#f47230','chosen (unrestricted)'),(x['a'],'#257de0','best color-consistent')]]
    good=iv>0; sm=nd.gaussian_filter1d(np.where(good,f,np.nan),1.5)
    for c,(a,b,lines,tt) in enumerate([(w.min(),w.max(),[],'full spectrum'),(8470,8700,CAT,'Ca II triplet'),(6520,6610,[6562.8],'Hα')]):
        ax=fig.add_subplot(gs[r,c]); sel=(w>a)&(w<b)
        if sel.sum()<20:
            ax.text(0.5,0.5,'outside coverage',ha='center',transform=ax.transAxes,color='0.5'); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(tt,loc='left',fontsize=9); continue
        ax.plot(w[sel],sm[sel],color='#191919',lw=0.6 if c else 0.4,label='data')
        for mm,v,col,lab,fi,ch in M:
            ax.plot(w[sel],mm[sel],color=col,lw=1.1 if c else 0.8,alpha=0.9,label=f"{lab}: {fi.split('lte_')[1].replace('_.fits','')}  v_obs {v:.0f}  χ²ᵣ {ch:.3f}")
            for lam in lines: ax.axvline(lam*(1+v/2.997924e5),color=col,ls=':',lw=0.9)
        for lam in lines: ax.axvline(lam*(1+(x['vo']-x['vcorr'])/2.997924e5),color='#7a3fb0',ls='--',lw=0.9)
        lo,hi=np.nanpercentile(sm[sel],[0.5,99.5]); ax.set_ylim(lo-0.15*(hi-lo),hi+0.1*(hi-lo)); ax.set_xlim(a,b)
        if c==0:
            ax.set_title(f"{kind}:  {x['sys']} {x['mask']} {x['obj']}   S/N {x['sn']:.1f}   (g−r)₀ {x['gr']:.2f} → color Teff {x['tc']:.0f} K   |Δv| vs other masks: chosen {abs(x['dvb']):.0f}, color-consistent {abs(x['dva']):.0f} km/s",loc='left',fontsize=9)
            ax.legend(fontsize=7.5,frameon=False,loc='lower left',ncol=3)
        else: ax.set_title(tt,loc='left',fontsize=9)
        ax.spines[['top','right']].set_visible(False)
fig.text(0.995,0.001,'dotted: line positions at each fit velocity; purple dashed: velocity from the other masks of the same star',ha='right',fontsize=8,color='#555555')
fig.savefig(FIG+'b16_sn5-10_outliers.png',dpi=85); print('saved')
for k,x in pick: print(k,x['sys'],x['mask'],x['obj'],round(x['sn'],1),round(x['gr'],2),int(x['tc']),'chosen',x['T']['file'][x['b']],'| consistent',x['T']['file'][x['a']],'| chi2 ratio',round(x['ca']/x['cb'],4))
