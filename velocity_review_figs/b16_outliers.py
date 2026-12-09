import glob, re, numpy as np, warnings; warnings.filterwarnings('ignore')
from astropy.table import Table
D='/Users/marla.geha/data_pypeit_v1.9_flatprior_stage2/dmost_alldata/'
latest={}
for f in glob.glob(D+'full_dmost_alldata_*.fits'):
    m=re.match(r".*full_dmost_alldata_(\d{8})_(.*)\.fits",f)
    if m is None: continue
    d,sy=m.groups()
    if sy not in latest or d>latest[sy][0]: latest[sy]=(d,f)
rows=[]   # one per star-mask measurement
for sy,(d,f) in sorted(latest.items()):
    t=Table.read(f)
    g,r=np.asarray(t['gmag_o'],float),np.asarray(t['rmag_o'],float); ge,re_=np.asarray(t['gmag_err'],float),np.asarray(t['rmag_err'],float)
    MV,ME,MT,MF,MS=[np.atleast_2d(np.asarray(t[c],float)) for c in ['mask_v','mask_v_err','mask_teff','mask_feh','mask_SN']]
    MZ=np.atleast_2d(np.asarray(t['mask_marz_flag'],float))
    for i in range(len(t)):
        if t['serendip'][i]==1 or not (g[i]>0 and r[i]>0 and np.hypot(ge[i],re_[i])<0.1): continue
        good=(ME[i]>0)&(MT[i]>0)&(MZ[i]<2)&np.isfinite(MV[i])
        for j in np.where(good)[0]:
            oth=good.copy(); oth[j]=False
            if oth.sum():
                w=1/ME[i][oth]**2; vo=np.sum(w*MV[i][oth])/w.sum(); eo=1/np.sqrt(w.sum())
            else: vo=eo=np.nan
            rows.append((sy,i,g[i]-r[i],r[i],MT[i][j],MF[i][j],MS[i][j],MV[i][j],ME[i][j],vo,eo,float(t['Pmem'][i]),float(t['v_chi2'][i]) if np.isfinite(t['v_chi2'][i]) else np.nan,str(t['objname'][i])))
R=np.array(rows,dtype=[('sys','U20'),('i','i4'),('gr','f8'),('r','f8'),('teff','f8'),('feh','f8'),('sn','f8'),('v','f8'),('ve','f8'),('vo','f8'),('eo','f8'),('pmem','f8'),('vchi2','f8'),('name','U40')])
np.save('b16_rows.npy',R)
print(len(latest),'systems,',len(R),'star-mask measurements with photometry (err<0.1) and a template;',len(set(zip(R['sys'],R['i']))),'stars')
# global color-Teff relation, iteratively clipped, fit on S/N>10
s=(R['sn']>10)&(R['gr']>-0.3)&(R['gr']<1.8)
for it in range(5):
    c=np.polyfit(R['gr'][s],R['teff'][s],3); res=R['teff']-np.polyval(c,R['gr'])
    rs=1.4826*np.median(np.abs(res[s])); s=s&(np.abs(res)<3*rs)
print(f'cubic Teff(g-r) coeffs {np.round(c,1)}; robust scatter (S/N>10) {rs:.0f} K')
np.save('b16_coef.npy',c)
dT=R['teff']-np.polyval(c,np.clip(R['gr'],-0.3,1.8)); out=np.abs(dT)>900; R2=R
print(f'outliers |ΔT|>900 K: {out.sum()} of {len(R)} ({100*out.mean():.1f}%); template hotter than color: {np.sum(dT>900)}, cooler: {np.sum(dT<-900)}')
print('\noutlier fraction by S/N:')
for a,b in [(0,5),(5,10),(10,20),(20,50),(50,1e9)]:
    m=(R['sn']>=a)&(R['sn']<b); print(f'  S/N {a:>3}-{b if b<1e9 else "":<4} N {m.sum():6d}  outliers {100*np.mean(out[m]):5.1f}%')
rep=np.isfinite(R['vo'])
z=(R['v']-R['vo'])/np.hypot(R['ve'],R['eo']); dv=np.abs(R['v']-R['vo'])
print(f'\nrepeat-star test ({rep.sum()} measurements with another mask of the same star): velocity vs the other masks')
print(f"{'group':34s} {'N':>6s} {'median|z|':>9s} {'|z|>3':>7s} {'|dv|>20':>8s} {'|dv|>100':>8s} {'median S/N':>10s}")
def line(lab,m):
    m=m&rep; print(f"{lab:34s} {m.sum():6d} {np.median(np.abs(z[m])):9.2f} {100*np.mean(np.abs(z[m])>3):6.1f}% {100*np.mean(dv[m]>20):7.1f}% {100*np.mean(dv[m]>100):7.1f}% {np.median(R['sn'][m]):10.1f}")
line('Teff consistent with color',~out); line('Teff outlier |ΔT|>900 K',out)
line('  outlier, template too hot',dT>900); line('  outlier, template too cool',dT<-900)
for a,b in [(0,5),(5,10),(10,20),(20,1e9)]:
    m=(R['sn']>=a)&(R['sn']<b); line(f'S/N {a}-{b if b<1e9 else "up"}: consistent',m&~out); line(f'S/N {a}-{b if b<1e9 else "up"}: outlier',m&out)
