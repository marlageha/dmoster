import json, pickle, numpy as np
from collections import defaultdict
from scipy.optimize import curve_fit
R=[r for r in pickle.load(open('vig_rows_all.pkl','rb')) if 2300<r['wmax']-r['wmin']<2900 and r['wmax']<=9600]
mw=defaultdict(list)
for r in R: mw[(r['mask'],r['exp'])].append(r['wmin'])
for r in R: r['dw']=r['wmin']-np.median(mw[(r['mask'],r['exp'])])
P=json.load(open('vig_proposal_allmasks.json')); SG={'MSC01':-1,'MSC04':1}
def base(d,x,side='blue'):
    p=P[f'{d}_{side}_T0.8']; return p['A']*np.clip(SG[d]*(np.asarray(x)-p['x0'])/1000.,0,None)**p['p']
OPT={}
# 2D: fit t = A*max(0,s(x-x0)/1000)^p * (1 + a*dw/1000) on binned medians
for d in ['MSC01','MSC04']:
    s=[r for r in R if r['det']==d and np.isfinite(r['b0.8'])]
    x=np.array([r['xpos'] for r in s]); dw=np.array([r['dw'] for r in s]); y=np.array([r['b0.8']-r['wmin'] for r in s])
    xs,ds,ys,ns=[],[],[],[]
    for a in range(0,2050,100):
        for b0,b1 in [(-400,-150),(-150,-50),(-50,50),(50,150),(150,400)]:
            q=(np.abs(x-a-50)<50)&(dw>=b0)&(dw<b1)
            if q.sum()>=20: xs.append(a+50); ds.append(np.median(dw[q])); ys.append(np.median(y[q])); ns.append(q.sum())
    xs,ds,ys,ns=map(np.array,(xs,ds,ys,ns))
    p0=list(P[f'{d}_blue_T0.8'].values())+[0.]
    f2=lambda X,A,x0,p,a: A*np.clip(SG[d]*(X[0]-x0)/1000.,0,None)**p*np.clip(1+a*X[1]/1000.,0,None)
    popt,_=curve_fit(f2,np.vstack([xs,ds]),ys,p0=p0,sigma=1/np.sqrt(ns),bounds=([0,0,0.5,-5],[3000,2100,4,10]))
    OPT[d]=dict(A=popt[0],x0=popt[1],p=popt[2],a=popt[3])
    print(f'{d} blue 2D fit: A {popt[0]:.0f} x0 {popt[1]:.0f} p {popt[2]:.2f}  dw coefficient a {popt[3]:.2f} per 1000 A  (trim x {1+popt[3]*0.2:.2f} at dw=+200, x {1-popt[3]*0.2:.2f} at dw=-200)')
json.dump(OPT,open('vig_blue2d.json','w'))
def trim_opt(name,d,x,dw):
    if d not in SG: return np.zeros_like(np.asarray(x,float))
    b=base(d,x)
    if name=='A: xpos median +25':  t=b+np.minimum(25,b)
    if name.startswith('B'):
        M=float(name.split('+')[1].split()[0]); t=b+np.minimum(M,b)
    if name=='C: xpos 75th pct +25':
        t=None
    if name=='D: xpos+dw median +25':
        o=OPT[d]; b2=o['A']*np.clip(SG[d]*(np.asarray(x)-o['x0'])/1000.,0,None)**o['p']*np.clip(1+o['a']*np.asarray(dw)/1000.,0,None); t=b2+np.minimum(25,b2)
    if name=='E: xpos+dw median +50':
        o=OPT[d]; b2=o['A']*np.clip(SG[d]*(np.asarray(x)-o['x0'])/1000.,0,None)**o['p']*np.clip(1+o['a']*np.asarray(dw)/1000.,0,None); t=b2+np.minimum(50,b2)
    return np.where(t>10,t,0)
# C: 75th percentile xpos curve
C={}
for d in ['MSC01','MSC04']:
    s=[r for r in R if r['det']==d and np.isfinite(r['b0.8'])]; x=np.array([r['xpos'] for r in s]); y=np.array([r['b0.8']-r['wmin'] for r in s])
    xb=np.arange(25,2050,50); n=np.array([np.sum(np.abs(x-b)<25) for b in xb]); yb=np.array([np.percentile(y[np.abs(x-b)<25],75) if k>=15 else np.nan for b,k in zip(xb,n)]); g=np.isfinite(yb)
    popt,_=curve_fit(lambda X,A,x0,p: A*np.clip(SG[d]*(X-x0)/1000.,0,None)**p,xb[g],yb[g],p0=list(P[f'{d}_blue_T0.8'].values()),sigma=1/np.sqrt(n[g]),bounds=([0,0,0.5],[3000,2100,4]))
    C[d]=popt; print(f'{d} blue 75th-percentile curve: A {popt[0]:.0f} x0 {popt[1]:.0f} p {popt[2]:.2f}')
json.dump({k:list(v) for k,v in C.items()},open('vig_blue75.json','w'))
names=['current','A: xpos median +25','B: xpos median +50','B: xpos median +100','C: xpos 75th pct +25','D: xpos+dw median +25','E: xpos+dw median +50']
print('\nblue end: % of vignetted slits (measured 0.8 trim > 30 A) fully trimmed (within 10 A) | mean trim (A) | % of slits trimmed > 100 A beyond their measured edge (over-trim)')
for d in ['MSC01','MSC04']:
    s=[r for r in R if r['det']==d and np.isfinite(r['b0.8'])]
    x=np.array([r['xpos'] for r in s]); dw=np.array([r['dw'] for r in s]); y=np.array([r['b0.8']-r['wmin'] for r in s]); vig=y>30
    for nm in names:
        if nm=='current': t=np.array([r['cur_b']-r['wmin'] for r in s])
        elif nm.startswith('C'):
            A_,x0,p=C[d]; b=A_*np.clip(SG[d]*(x-x0)/1000.,0,None)**p; t=np.where(b>10,b+np.minimum(25,b),0)
        else: t=trim_opt(nm,d,x,dw)
        print(f'  {d} {nm:24s}: covered {100*np.mean(t[vig]>=y[vig]-10):4.0f}%   mean trim {np.mean(t):4.0f}   over-trim >100 A {100*np.mean(t-y>100):4.1f}%')
