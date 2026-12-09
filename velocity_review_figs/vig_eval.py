import sys, pickle, numpy as np, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0,'/Users/marla.geha/claude-projects/dmoster'); sys.path.insert(0,'/Users/marla.geha/claude-projects')
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
T=float(sys.argv[1]) if len(sys.argv)>1 else 0.8
R=pickle.load(open('vig_rows.pkl','rb'))
A=lambda k,sel: np.array([r[k] for r in sel],dtype=float)
R=[r for r in R if np.isfinite(r[f'b{T}']) and np.isfinite(r[f'r{T}'])]
span=A('wmax',R)-A('wmin',R); print(len(R),'slit-exposures; spectral span (A): median',np.median(span),' 5-95%',np.percentile(span,[5,95]).round())
for r in R:
    r['db']=r[f'b{T}']-r['wmin']; r['dr']=r['wmax']-r[f'r{T}']; r['cdb']=r['cur_b']-r['wmin']; r['cdr']=r['wmax']-r['cur_r']
dets=sorted(set(r['det'] for r in R))
print(f'\nEdge offsets from the spectrum ends at throughput {T} (A), median and 90th percentile:')
for d in dets:
    s=[r for r in R if r['det']==d]
    print(f"  {d}: N {len(s):5d}  blue {np.median(A('db',s)):6.0f} / {np.percentile(A('db',s),90):6.0f}   red {np.median(A('dr',s)):6.0f} / {np.percentile(A('dr',s),90):6.0f}")
fig,axs=plt.subplots(2,2,figsize=(14,9),constrained_layout=True,sharey='row')
for c,d in enumerate(['MSC01','MSC04']):
    s=[r for r in R if r['det']==d and 2300<r['wmax']-r['wmin']<2900]
    x=A('xpos',s); o=np.argsort(x)
    for rr,(k,ck,lab) in enumerate([('db','cdb','blue end'),('dr','cdr','red end')]):
        ax=axs[rr,c]
        ax.scatter(x,A(k,s),s=6,color='#257de0',alpha=0.35,edgecolor='none',label=f'measured edge, throughput {T}')
        ax.plot(x[o],A(ck,s)[o],color='#f47230',lw=1.5,label='current model')
        # running median
        bins=np.arange(0,2100,100); xm=[];ym=[]
        for a in bins:
            q=(x>=a)&(x<a+100)
            if q.sum()>=8: xm.append(a+50); ym.append(np.median(A(k,s)[q]))
        ax.plot(xm,ym,'o-',color='#191919',ms=4,lw=1.2,label='running median (100 px bins)')
        ax.set_title(f'{d}, {lab}',loc='left',fontsize=10); ax.set_xlabel('slit xpos (pixels)'); ax.set_ylabel('trim from spectrum end (Å)')
        ax.set_ylim(-20,800); ax.legend(frameon=False,fontsize=8,loc='upper center')
        ax.spines[['top','right']].set_visible(False)
fig.savefig(f'/Users/marla.geha/claude-projects/dmoster/velocity_review_figs/vig_edges_T{T}.png',dpi=100)
# quantify over / under trimming vs current
for d in ['MSC01','MSC04']:
    s=[r for r in R if r['det']==d]
    for k,ck,lab in [('db','cdb','blue'),('dr','cdr','red')]:
        diff=A(ck,s)-A(k,s)
        print(f"{d} {lab}: current trims too little by >50 A in {100*np.mean(diff<-50):.0f}%, too much by >50 A in {100*np.mean(diff>50):.0f}%  (median current−measured {np.median(diff):+.0f} A)")
