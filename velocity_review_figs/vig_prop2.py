'''Proposal: xpos-only trims t(xpos) = A * max(0, s*(xpos - x0)/1000)^p  (s=+1 MSC04, -1 MSC01),
fitted to the per-50px-bin median of all slits' measured edges.'''
import sys, json, pickle, numpy as np, warnings; warnings.filterwarnings('ignore')
from scipy.optimize import curve_fit
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
ROWS=sys.argv[1]; FIG=sys.argv[2] if len(sys.argv)>2 else 'vig_proposal_curves'
R=[r for r in pickle.load(open(ROWS,'rb')) if 2300<r['wmax']-r['wmin']<2900 and r['wmax']<=9600]
SGN={'MSC01':-1,'MSC04':1}
def model(x,A,x0,p,sg): return A*np.clip(sg*(x-x0)/1000.,0,None)**p
def trims(s,side,T):
    k=f'b{T}' if side=='blue' else f'r{T}'
    return np.array([(r[k]-r['wmin']) if side=='blue' else (r['wmax']-r[k]) for r in s],float)
out={}; fig,axs=plt.subplots(2,2,figsize=(14,9),constrained_layout=True)
print(f'{len(R)} slit-exposures')
for c,d in enumerate(['MSC01','MSC04']):
    s=[r for r in R if r['det']==d]; x=np.array([r['xpos'] for r in s]); sg=SGN[d]
    cur={side:np.array([(r['cur_b']-r['wmin']) if side=='blue' else (r['wmax']-r['cur_r']) for r in s]) for side in ('blue','red')}
    for rr,side in enumerate(['blue','red']):
        ax=axs[rr,c]; o=np.argsort(x)
        y8=trims(s,side,0.8); ax.scatter(x,y8,s=3,color='#c3c3c3',alpha=0.4,edgecolor='none',label=f'measured edges, all slits ({np.isfinite(y8).sum()}), 0.8')
        ax.plot(x[o],cur[side][o],color='#f47230',lw=1.8,label='current model')
        for T,col in [(0.8,'#191919'),(0.9,'#9bc2ef')]:
            y=trims(s,side,T); ok=np.isfinite(y)
            xb=np.arange(25,2050,50); n=np.array([np.sum(ok&(np.abs(x-b)<25)) for b in xb])
            yb=np.array([np.median(y[ok&(np.abs(x-b)<25)]) if k>=15 else np.nan for b,k in zip(xb,n)]); g=np.isfinite(yb)
            p0=[400,1500 if sg<0 else 600,1.3]
            popt,_=curve_fit(lambda xx,A,x0,p: model(xx,A,x0,p,sg),xb[g],yb[g],p0=p0,sigma=1/np.sqrt(n[g]),bounds=([0,0,0.5],[3000,2100,4]))
            xx=np.arange(0,2048); yy=model(xx,*popt,sg)
            out[f'{d}_{side}_T{T}']=dict(A=popt[0],x0=popt[1],p=popt[2])
            if T==0.8: ax.plot(xb[g],yb[g],'o',color=col,ms=3.5)
            if T==0.8:
                ax.plot(xx,yy,color=col,lw=1.8,label=f'fit to median 0.8 edge: A={popt[0]:.0f}, x0={popt[1]:.0f}, p={popt[2]:.2f}')
                ax.plot(xx,np.where(yy>10,yy+25,0),color='#257de0',lw=2.0,label='proposal: fit + 25 Å margin')
            else:
                ax.plot(xb[g],yb[g],'o',color='#9bc2ef',ms=3,label='median 0.9 edge (noisy; for reference)')
            pred=model(x[ok],*popt,sg); res=y[ok]-pred
            print(f'  {d} {side} T{T}: A {popt[0]:6.1f}  x0 {popt[1]:6.0f}  p {popt[2]:4.2f} | trim at xpos 0/500/1000/1500/2000: {[int(model(q,*popt,sg)) for q in (0,500,1000,1500,2000)]} | bin-median rms about fit {np.sqrt(np.nanmean((yb[g]-model(xb[g],*popt,sg))**2)):4.0f} A')
        ax.set_ylim(-10,800); ax.set_xlim(0,2050); ax.set_xlabel('slit xpos (pixels)'); ax.set_ylabel('trim from spectrum end (Å)')
        ax.set_title(f'{d}, {side} end',loc='left',fontsize=10); ax.legend(frameon=False,fontsize=8,loc='upper center'); ax.spines[['top','right']].set_visible(False)
json.dump(out,open(FIG+'.json','w'))
fig.savefig(f'/Users/marla.geha/claude-projects/dmoster/velocity_review_figs/{FIG}.png',dpi=100)
