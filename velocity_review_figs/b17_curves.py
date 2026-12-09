import glob, re, json, numpy as np, warnings; warnings.filterwarnings('ignore')
from astropy.table import Table
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
D='/Users/marla.geha/data_pypeit_v1.9_flatprior_stage2/dmost_alldata/'
latest={}
for f in glob.glob(D+'full_dmost_alldata_*.fits'):
    m=re.match(r".*full_dmost_alldata_(\d{8})_(.*)\.fits",f)
    if m and (m.group(2) not in latest or m.group(1)>latest[m.group(2)][0]): latest[m.group(2)]=(m.group(1),f)
X={'gr':[],'gi':[]}; cnt=dict(lo=0,gr=0,gi_only=0,none=0)
for sy,(d,f) in sorted(latest.items()):
    t=Table.read(f)
    g,r,i=[np.asarray(t[c],float) for c in ('gmag_o','rmag_o','imag_o')]; ge,re_,ie=[np.asarray(t[c],float) for c in ('gmag_err','rmag_err','imag_err')]
    MT,MS,ME=[np.atleast_2d(np.asarray(t[c],float)) for c in ('mask_teff','mask_SN','mask_v_err')]
    okr=(g>0)&(r>0)&(g<30)&(r<30)&(np.hypot(ge,re_)<0.1); oki=(g>0)&(i>0)&(g<30)&(i<30)&(np.hypot(ge,ie)<0.1)
    for k in range(len(t)):
        if t['serendip'][k]==1: continue
        for j in np.where((MT[k]>0)&(ME[k]>0))[0]:
            sn=MS[k][j]
            if sn<=10:
                cnt['lo']+=1; cnt['gr' if okr[k] else ('gi_only' if oki[k] else 'none')]+=1
            if sn>=25:
                if okr[k]: X['gr'].append((g[k]-r[k],MT[k][j],sn))
                if oki[k]: X['gi'].append((g[k]-i[k],MT[k][j],sn))
print('low-S/N (<=10) star-mask measurements:',cnt['lo'],' with g-r:',cnt['gr'],f"({100*cnt['gr']/cnt['lo']:.0f}%)",' g-i only:',cnt['gi_only'],' neither:',cnt['none'])
fig,axs=plt.subplots(1,2,figsize=(13,5),constrained_layout=True); OUT={}
for ax,(c,lim) in zip(axs,[('gr',(-0.35,1.7)),('gi',(-0.6,2.6))]):
    a=np.array(X[c]); col,T=a[:,0],a[:,1]; s=(col>lim[0])&(col<lim[1])
    for it in range(6):   # iterative 3-sigma-clipped quartic in color, fit to Teff
        p=np.polyfit(col[s],T[s],4); res=T-np.polyval(p,col); sig=1.4826*np.median(np.abs(res[s]))
        s=(col>lim[0])&(col<lim[1])&(np.abs(res)<3*sig)
    # binned robust scatter
    edges=np.linspace(lim[0],lim[1],12); bs=[]
    for a0,a1 in zip(edges[:-1],edges[1:]):
        q=s&(col>=a0)&(col<a1)
        if q.sum()>=20: bs.append((round(0.5*(a0+a1),2),int(q.sum()),round(float(1.4826*np.median(np.abs(res[q]-np.median(res[q]))))),round(float(np.median(res[q])))))
    OUT[c]=dict(coef=list(p),sigma=float(sig),range=lim,N=int(s.sum()))
    print(f'\n{c}: N={s.sum()} (S/N>=25), quartic coef {np.round(p,1)}, robust 1-sigma {sig:.0f} K, clipped {np.sum(~s)}')
    print('   bin center, N, robust sigma, median resid:',bs)
    ax.scatter(col,T+(np.random.default_rng(0).random(len(T))-0.5)*150,s=3,color='#8a8a8a',alpha=0.3,lw=0)
    xx=np.linspace(*lim,200); ax.plot(xx,np.polyval(p,xx),color='#191919',lw=1.5,label=f'quartic, S/N ≥ 25 (N={s.sum()})')
    ax.fill_between(xx,np.polyval(p,xx)-sig,np.polyval(p,xx)+sig,color='#257de0',alpha=0.2,label=f'±1σ = {sig:.0f} K')
    if c=='gr': ax.plot(xx,np.polyval([-1025.7,1928.2,-2728.7,6653.7],xx),color='#f47230',lw=1,ls='--',label='B16 cubic (S/N > 10)')
    ax.set_xlabel(f"({c[0]} − {c[1]})$_0$"); ax.set_ylabel('template Teff (K), ±75 K jitter'); ax.set_xlim(*lim); ax.set_ylim(2300,8500)
    ax.legend(frameon=False,fontsize=9); ax.spines[['top','right']].set_visible(False)
    ax.set_title(f'template Teff vs {c[0]}−{c[1]}, all systems, S/N ≥ 25',loc='left',fontsize=10)
fig.savefig('/Users/marla.geha/claude-projects/dmoster/velocity_review_figs/b17_color_teff_curves.png',dpi=110)
json.dump(OUT,open('b17_curves.json','w'),indent=1)
