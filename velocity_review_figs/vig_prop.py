'''Proposal: xpos-only vignetting trims for MSC01/MSC04, fitted to a percentile of all slits.'''
import sys, json, pickle, numpy as np, warnings; warnings.filterwarnings('ignore')
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
ROWS=sys.argv[1]; PCTS=[50,75]; TB,TR=0.8,0.9; FLOOR=10.
R=[r for r in pickle.load(open(ROWS,'rb')) if 2300<r['wmax']-r['wmin']<2900]
def trims(s,side):
    k=f'b{TB}' if side=='blue' else f'r{TR}'
    return np.array([(r[k]-r['wmin']) if side=='blue' else (r['wmax']-r[k]) for r in s],float)
def cur(s,side): return np.array([(r['cur_b']-r['wmin']) if side=='blue' else (r['wmax']-r['cur_r']) for r in s],float)
out={}; fig,axs=plt.subplots(2,2,figsize=(14,9),constrained_layout=True)
print(f'{len(R)} slit-exposures; blue edge at {TB}, red edge at {TR} throughput')
for c,d in enumerate(['MSC01','MSC04']):
    s=[r for r in R if r['det']==d]; x=np.array([r['xpos'] for r in s])
    for rr,side in enumerate(['blue','red']):
        y=trims(s,side); ok=np.isfinite(y); ax=axs[rr,c]
        ax.scatter(x[ok],y[ok],s=3,color='#9bc2ef',alpha=0.35,edgecolor='none',label=f'measured, all slits ({ok.sum()})')
        o=np.argsort(x); ax.plot(x[o],cur(s,side)[o],color='#f47230',lw=1.6,label='current model')
        xb=np.arange(25,2050,50)
        for p,col,ls in [(50,'#191919','-'),(75,'#257de0','-')]:
            yb=np.array([np.nanpercentile(y[ok&(np.abs(x-b)<50)],p) if np.sum(ok&(np.abs(x-b)<50))>=15 else np.nan for b in xb])
            g=np.isfinite(yb)
            # VIGNETTED SIDE OF THE DETECTOR ONLY; CUBIC IN xpos, CLIPPED AT 0, < FLOOR -> 0
            reg=g&((xb<1500) if d=='MSC01' else (xb>500))
            cf=np.polyfit(xb[reg],yb[reg],3)
            xx=np.arange(0,2048); yy=np.clip(np.polyval(cf,xx),0,None)
            if d=='MSC01': yy[xx>=1500]=0; 
            else: yy[xx<=500]=0
            yy[yy<FLOOR]=0
            # MAKE MONOTONIC TOWARD THE DETECTOR EDGE
            yy=np.maximum.accumulate(yy[::-1])[::-1] if d=='MSC01' else np.maximum.accumulate(yy)
            out[f'{d}_{side}_p{p}']=dict(coef=list(cf),xpos=xx[::16].tolist(),trim=np.round(yy[::16],1).tolist())
            ax.plot(xb[g],yb[g],'o',color=col,ms=3)
            ax.plot(xx,yy,color=col,lw=1.6,ls=ls,label=f'proposal: {p}th percentile of slits')
            pred=np.interp(x[ok],xx,yy); cov=np.mean(pred>=y[ok]-10)
            vig=y[ok]>30
            print(f'  {d} {side} p{p}: slits fully covered {100*cov:5.1f}% (of vignetted slits {100*np.mean((pred>=y[ok]-10)[vig]):5.1f}%); median extra trim beyond measured edge {np.median(np.clip(pred-y[ok],0,None)):4.0f} A; mean trim {np.mean(pred):4.0f} A')
        cc=cur(s,side)[ok]; print(f'  {d} {side} current: slits fully covered {100*np.mean(cc>=y[ok]-10):5.1f}% (of vignetted slits {100*np.mean((cc>=y[ok]-10)[y[ok]>30]):5.1f}%); mean trim {np.mean(cc):4.0f} A')
        ax.set_ylim(-10,900); ax.set_xlim(0,2050); ax.set_xlabel('slit xpos (pixels)'); ax.set_ylabel('trim from spectrum end (Å)')
        ax.set_title(f'{d}, {side} end (edge at {TB if side=="blue" else TR} throughput)',loc='left',fontsize=10); ax.legend(frameon=False,fontsize=8,loc='upper center'); ax.spines[['top','right']].set_visible(False)
json.dump(out,open('vig_prop.json','w'))
fig.savefig('/Users/marla.geha/claude-projects/dmoster/velocity_review_figs/vig_proposal_curves.png',dpi=100)
