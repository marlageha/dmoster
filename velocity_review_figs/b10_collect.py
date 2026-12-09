import glob, numpy as np, pickle
from astropy.io import fits
rows=[]
for f in sorted(glob.glob('/Users/marla.geha/data_pypeit_v1.9_flatprior_stage2/*/dmost/dmost_ew_*.fits')):
    try: h=fits.open(f); s=h[2].data; m=h[1].data
    except Exception: continue
    n=s.dtype.names
    if 'emcee_kertosis' not in n or s['emcee_w'].ndim!=2 or len(m)!=s['emcee_w'].shape[1]: continue
    mk=f.split('/')[-3]
    for j in range(len(m)):
        ok=(s['marz_flag']<2)&(s['emcee_f_acc'][:,j]>0)&(s['SN'][:,j]>10)
        for i in np.where(ok)[0]:
            g=(s['emcee_good'][i]==1); g[j]=False
            vo=np.nan
            if g.sum(): e=np.maximum(s['emcee_v_err'][i][g],0.1); vo=np.average(s['emcee_v'][i][g],weights=1/e**2)
            rows.append((mk,j,str(s['objname'][i]),s['SN'][i,j],s['emcee_good'][i,j],s['emcee_f_acc'][i,j],s['emcee_skew'][i,j],s['emcee_kertosis'][i,j],
                         s['emcee_w'][i,j],s['emcee_v'][i,j],s['emcee_v_err'][i,j],vo,s['chi2_v'][i]+m['vhelio'][j]-0.1,s['emcee_burnin'][i,j],s['emcee_converge'][i,j]))
R=np.array(rows,dtype=[('mask','U24'),('j',int),('obj','U32'),('sn',float),('good',int),('facc',float),('skew',float),('kurt',float),('w',float),('v',float),('verr',float),('vo',float),('vchi2',float),('burn',int),('conv',int)])
pickle.dump(R,open('b10_data.pkl','wb')); print(len(R))
