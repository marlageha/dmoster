import sys, os, json, pickle, numpy as np, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0,'/Users/marla.geha/claude-projects/dmoster'); sys.path.insert(0,'/Users/marla.geha/claude-projects')
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from collections import defaultdict
from astropy.io import fits
from dmost import dmost_utils as du
D='/private/tmp/claude-502/s/714113739337/scratchpad/vreview/'
P=json.load(open(D+'vig_proposal_allmasks.json')); CO=json.load(open(D+'vig_blue_dwcoef.json')); SG={'MSC01':-1,'MSC04':1}
R=[r for r in pickle.load(open(D+'vig_rows_all.pkl','rb')) if 2300<r['wmax']-r['wmin']<2900 and r['wmax']<=9600]
mw=defaultdict(list)
for r in R: mw[(r['mask'],r['exp'])].append(r['wmin'])
for r in R: r['dw']=r['wmin']-np.median(mw[(r['mask'],r['exp'])])
def curve(d,side,x):
    p=P[f'{d}_{side}_T0.8']; return p['A']*max(0,SG[d]*(x-p['x0'])/1000.)**p['p']
def cuts(r):
    d,x,dw=r['det'],r['xpos'],r['dw']; out={}
    rb=curve(d,'red',x); red=rb+min(25,rb) if rb>10 else 0
    b=curve(d,'blue',x)
    bd=max(0,b+(CO[d]['pos']*max(dw,0)+CO[d]['neg']*min(dw,0) if b>30 else 0))
    for nm,t in [('A: xpos +25',b+min(25,b) if b>10 else 0),('B: xpos +50',b+min(50,b) if b>10 else 0),('D: xpos+dw +50',bd+min(50,bd) if bd>10 else 0)]:
        out[nm]=(r['wmin']+t, min(r['wmax']-red,9600.))
    return out
seed=int(sys.argv[1]); out=sys.argv[2]
rng=np.random.default_rng(seed)
pool=[r for r in R if r['exp']==0 and r['sn']>15 and ((r['det']=='MSC01' and r['xpos']<1300) or (r['det']=='MSC04' and r['xpos']>800))]
pick=[pool[k] for k in rng.choice(len(pool),8,replace=False)]
STY={'current':('#f47230','--',1.6),'A: xpos +25':('#257de0','-',1.4),'B: xpos +50':('#0b3e86','-',1.4),'D: xpos+dw +50':('#7a3fb0',':',1.8)}
fig=plt.figure(figsize=(17,2.9*len(pick)),constrained_layout=True); gs=fig.add_gridspec(len(pick),2,width_ratios=[2.6,1])
for row,r in enumerate(pick):
    Pm=f"/Users/marla.geha/data_pypeit_v1.9/{r['mask']}/"; s,m=du.read_dmost(Pm+f"dmost/dmost_{r['mask']}.fits")
    h=fits.open(Pm+'Science/'+m['spec1d_filename'][0]); x=s[r['slit']]
    w,f,iv,sky=du.load_spectrum(x,0,h); w,f=np.asarray(w,float),np.asarray(f,float); o=np.argsort(w); w,f=w[o],f[o]
    C={'current':(r['cur_b'],r['cur_r'])}; C.update(cuts(r))
    mid=(w>w.min()+700)&(w<w.max()-700); lo,hi=np.percentile(f[mid],[0.5,99.5]); hi=hi+0.25*(hi-lo)
    for c,(a,b) in enumerate([(w.min(),w.max()),(w.min(),w.min()+900)]):
        ax=fig.add_subplot(gs[row,c]); sel=(w>=a)&(w<=b)
        ax.plot(w[sel],f[sel],color='#191919',lw=0.4)
        for nm,(cb,cr) in C.items():
            col,ls,lw=STY[nm]; ax.axvline(cb,color=col,ls=ls,lw=lw,label=f'{nm}: {cb:.0f}–{cr:.0f}' if c==0 else None)
            if c==0: ax.axvline(cr,color=col,ls=ls,lw=lw)
        ax.set_xlim(a-10,b+10); ax.set_ylim(min(0,lo),hi); ax.spines[['top','right']].set_visible(False)
        if c==0:
            ax.set_title(f"{r['mask']} {r['obj'] if r['obj'] not in ('',r['mask']) else '#%d'%r['slit']}   {r['det']} xpos {r['xpos']:.0f}   dw {r['dw']:+.0f} Å   S/N {r['sn']:.0f}   (unsmoothed flux, exposure 1)",loc='left',fontsize=9)
            ax.legend(fontsize=7.3,frameon=False,loc='lower center',ncol=4)
        else: ax.set_title('blue end (first 900 Å)',loc='left',fontsize=9)
fig.savefig(out,dpi=80); print(out,[(r['mask'],r['det'],int(r['xpos']),int(r['dw'])) for r in pick])
