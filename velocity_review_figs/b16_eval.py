import sys, os, glob, pickle, numpy as np, warnings; warnings.filterwarnings('ignore')
os.environ.setdefault('DEIMOS_RAW','/Users/marla.geha/Dropbox/DEIMOS/')
sys.path.insert(0,'/Users/marla.geha/claude-projects/dmoster'); sys.path.insert(0,'/Users/marla.geha/claude-projects')
OUT='/private/tmp/claude-502/s/714113739337/scratchpad/vreview/b16/'; FIG='/Users/marla.geha/claude-projects/dmoster/velocity_review_figs/'
WIN=1000.
res=[x for x in pickle.load(open(OUT+'b16_results.pkl','rb')) if not x['err']]
errs=[x for x in pickle.load(open(OUT+'b16_results.pkl','rb')) if x['err']]
def allowed(T,tc): return (np.abs(T['teff']-tc)<=WIN) | ((tc>6000)&(T['teff']>=tc-WIN))
for x in res:
    T=x['T']; ok=np.isfinite(T['chi2'])&(T['chi2']>0.1); b=np.where(ok)[0][np.argmin(T['chi2'][ok])]
    al=ok&allowed(T,x['tc']); a=np.where(al)[0][np.argmin(T['chi2'][al])] if al.any() else b
    x['b'],x['a']=b,a
    x['vb'],x['va']=T['v'][b]+x['vcorr'],T['v'][a]+x['vcorr']
    x['tb'],x['ta']=T['teff'][b],T['teff'][a]; x['cb'],x['ca']=T['chi2'][b],T['chi2'][a]
    x['dvb'],x['dva'],x['dvp']=x['vb']-x['vo'],x['va']-x['vo'],x['v_prod']-x['vo']
    x['out_b']=abs(x['tb']-x['tc'])>900
A=lambda k,sel=None: np.array([x[k] for x in (sel if sel is not None else res)])
print(f'{len(res)} refits ({len(errs)} skipped: {sorted(set(e["err"].split(":")[0][:30] for e in errs))[:5]})')
def block(lab,sel):
    if not sel: return
    dvp,dvb,dva=[np.abs(A(k,sel)) for k in ('dvp','dvb','dva')]
    f=lambda d,c: f'{100*np.mean(d>c):5.1f}%'
    print(f"{lab:38s} {len(sel):5d} | prod emcee {f(dvp,20)} {f(dvp,100)} | unrestricted {f(dvb,20)} {f(dvb,100)} | color-restricted {f(dva,20)} {f(dva,100)} | changed tmpl {100*np.mean(A('a',sel)!=A('b',sel)):5.1f}%")
print(f"{'':38s} {'N':>5s} |  |dv|>20 / >100 km/s vs other masks of the same star")
out=[x for x in res if x['group']=='outlier']; con=[x for x in res if x['group']=='control']
block('outliers (production template)',out); block('controls',con)
block('  outlier, production too hot',[x for x in out if x['teff_prod']>x['tc']]); block('  outlier, production too cool',[x for x in out if x['teff_prod']<x['tc']])
for a,b in [(0,5),(5,10),(10,20),(20,1e9)]:
    block(f'  outliers S/N {a}-{b if b<1e9 else "up"}',[x for x in out if a<=x['sn']<b])
block('  outliers g-r < 0.2',[x for x in out if x['gr']<0.2]); block('  outliers g-r >= 0.2',[x for x in out if x['gr']>=0.2])
ch=[x for x in res if x['a']!=x['b']]
dvb,dva=np.abs(A('dvb',ch)),np.abs(A('dva',ch))
print(f"\nwhere the restriction changed the template ({len(ch)}): improved by >20 km/s {np.sum(dvb-dva>20)}, worsened by >20 {np.sum(dva-dvb>20)}, within 20 {np.sum(np.abs(dva-dvb)<=20)}")
print(f"  reduced chi2 cost of restriction: median {np.median(A('ca',ch)/A('cb',ch)):.3f}x, 90th pct {np.percentile(A('ca',ch)/A('cb',ch),90):.3f}x")
print(f"  new unrestricted solver already color-consistent for {100*np.mean(~A('out_b',out)):.0f}% of production outliers")
pickle.dump(res,open(OUT+'b16_eval.pkl','wb'))

# ---------- figure 1: |dv| before vs after
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
fig,axs=plt.subplots(1,2,figsize=(13,5.6),constrained_layout=True)
ax=axs[0]
for grp,col,lab in [('control','#8a8a8a','controls'),('outlier','#257de0','color–Teff outliers')]:
    s=[x for x in res if x['group']==grp]; ax.scatter(np.abs(A('dvb',s)),np.abs(A('dva',s)),s=12,color=col,alpha=0.6,edgecolor='none',label=f'{lab} ({len(s)})')
ax.set_xscale('symlog',linthresh=5); ax.set_yscale('symlog',linthresh=5); lim=[0,2000]; ax.plot(lim,lim,color='#191919',lw=0.8)
for c in (20,): ax.axvline(c,color='0.8',lw=0.8,ls=':'); ax.axhline(c,color='0.8',lw=0.8,ls=':')
ax.set_xlim(0,2000); ax.set_ylim(0,2000); ax.set_xlabel('|v − other masks|, unrestricted template (km/s)'); ax.set_ylabel('|v − other masks|, color-restricted (km/s)')
ax.legend(frameon=False,fontsize=9,loc='upper left'); ax.set_title('Velocity agreement with the same star on other masks',loc='left',fontsize=10)
ax.text(0.97,0.03,'below the line: restriction helps',transform=ax.transAxes,ha='right',fontsize=8.5,color='#555555')
ax=axs[1]; bins=[(0,5),(5,10),(10,20),(20,1e9)]; xs=np.arange(len(bins)); wbar=0.26
for k,(key,col,lab) in enumerate([('dvp','#c3c3c3','production (emcee)'),('dvb','#8a8a8a','unrestricted (new solver)'),('dva','#257de0','color-restricted')]):
    y=[100*np.mean(np.abs(A(key,[x for x in out if a<=x['sn']<b]))>20) for a,b in bins]
    ax.bar(xs+(k-1)*wbar,y,wbar-0.03,color=col,label=lab)
    for xx,yy in zip(xs+(k-1)*wbar,y): ax.text(xx,yy+0.5,f'{yy:.0f}',ha='center',fontsize=8)
ax.set_xticks(xs); ax.set_xticklabels(['S/N 0–5','5–10','10–20','> 20']); ax.set_ylabel('outliers with |Δv| > 20 km/s (%)')
ax.legend(frameon=False,fontsize=9); ax.set_title('Color–Teff outliers: fraction with discrepant velocity',loc='left',fontsize=10); ax.spines[['top','right']].set_visible(False)
fig.savefig(FIG+'b16_refit_summary.png',dpi=115)
