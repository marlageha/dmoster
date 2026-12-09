# Per slit: exposure-combined velocity (random error only), coadd velocity, counts. From stage2 files.
import glob, pickle, numpy as np
from astropy.io import fits
rows=[]
for f in sorted(glob.glob('/Users/marla.geha/data_pypeit_v1.9_flatprior_stage2/*/dmost/dmost_ew_*.fits')):
    try: h=fits.open(f); s=h[2].data; m=h[1].data
    except Exception: continue
    if 'coadd_v' not in s.dtype.names or s['emcee_good'].ndim!=2: continue
    nexp=s['emcee_good'].shape[1]; mk=f.split('/')[-3]
    texp=np.array(m['exptime'],float)
    for i in range(len(s)):
        if s['marz_flag'][i]>2 or s['marz_flag'][i]==2: continue
        eg=s['emcee_good'][i]==1
        e=(s['emcee_v_err84'][i]-s['emcee_v_err16'][i])/2.
        run=s['emcee_f_acc'][i]>0     # exposures actually fit
        r=dict(mask=mk,i=i,ra=float(s['RA'][i]),dec=float(s['DEC'][i]),nexp=nexp,nrun=int(run.sum()),ngood=int(eg.sum()),
               SN=float(s['collate1d_SN'][i]),SNexp=np.array(s['SN'][i],float),
               ev=np.array(s['emcee_v'][i],float),ee=np.array(e,float),eg=eg,
               vC=float(s['coadd_v'][i]),eC=float((s['coadd_v_err84'][i]-s['coadd_v_err16'][i])/2.),cgood=int(s['coadd_good'][i]==1),
               dmost_v=float(s['dmost_v'][i]),dmost_err=float(s['dmost_v_err'][i]))
        if eg.any():
            w=1/e[eg]**2; r['vE']=float(np.sum(w*s['emcee_v'][i][eg])/w.sum()); r['eE']=float(np.sqrt(1/w.sum()))
            r['chi2E']=float(np.sum(w*(s['emcee_v'][i][eg]-r['vE'])**2))
        else: r['vE']=np.nan; r['eE']=np.nan; r['chi2E']=np.nan
        rows.append(r)
pickle.dump(rows,open('s3_rows.pkl','wb')); print(len(rows))
