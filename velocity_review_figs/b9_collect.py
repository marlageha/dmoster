import glob, numpy as np, pickle
from astropy.io import fits
rows=[]; crow=[]; mrow=[]
fs=sorted(glob.glob('/Users/marla.geha/data_pypeit_v1.9_flatprior_stage2/*/dmost/dmost_ew_*.fits'))
for f in fs:
    try: h=fits.open(f); s=h[2].data; m=h[1].data
    except Exception: continue
    n=s.dtype.names
    if 'emcee_w' not in n or s['emcee_w'].ndim!=2: continue
    nexp=s['emcee_w'].shape[1]
    if len(m)!=nexp: continue
    mk=f.split('/')[-3]; sw=np.array(m['slitwidth'],float); mjd=np.array(m['mjd'])
    star=(s['marz_flag']<2)
    for j in range(nexp):
        ok=star&(s['emcee_f_acc'][:,j]>0)
        for i in np.where(ok)[0]:
            # velocity of this exposure vs weighted mean of the star's OTHER good exposures
            g=(s['emcee_good'][i]==1); g[j]=False
            dv=np.nan; dve=np.nan
            if g.sum()>=1:
                e=np.maximum(s['emcee_v_err'][i][g],0.1)
                vo=np.average(s['emcee_v'][i][g],weights=1/e**2); eo=np.sqrt(1/np.sum(1/e**2))
                dv=s['emcee_v'][i,j]-vo; dve=np.hypot(s['emcee_v_err'][i,j],eo)
            rows.append((mk,sw[j],s['SN'][i,j],s['emcee_w'][i,j],s['emcee_w_err'][i,j],s['emcee_good'][i,j],s['emcee_f_acc'][i,j],
                         s['emcee_v'][i,j],s['emcee_v_err'][i,j],dv,dve,s['telluric_w'][i,j] if 'telluric_w' in n else np.nan,mjd[j]))
    if 'coadd_w' in n:
        ok=star&(s['coadd_f_acc']>0)
        for i in np.where(ok)[0]:
            crow.append((mk,np.median(sw),s['collate1d_SN'][i] if 'collate1d_SN' in n else np.nan,s['coadd_w'][i],s['coadd_w_err'][i],s['coadd_good'][i],s['coadd_f_acc'][i]))
dt=[('mask','U24'),('sw',float),('sn',float),('w',float),('werr',float),('good',int),('facc',float),('v',float),('verr',float),('dv',float),('dve',float),('tw',float),('mjd',float)]
R=np.array(rows,dtype=dt)
C=np.array(crow,dtype=[('mask','U24'),('sw',float),('sn',float),('w',float),('werr',float),('good',int),('facc',float)])
pickle.dump((R,C),open('b9_data.pkl','wb')); print(len(R),len(C))
