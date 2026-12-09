import sys, os, glob, time, numpy as np
os.environ.setdefault('DEIMOS_RAW','/Users/marla.geha/Dropbox/DEIMOS/')
sys.path.insert(0,'/Users/marla.geha/claude-projects/dmoster'); sys.path.insert(0,'/Users/marla.geha/claude-projects')
from astropy.io import fits
from astropy.table import Table
import scipy.ndimage as nd
from dmost import dmost_utils
from dmost.core import dmost_emcee as de, dmost_coadd_emcee as dc
OUT='/private/tmp/claude-502/s/714113739337/scratchpad/vreview/s2_run/'
D='/Users/marla.geha/data_pypeit_v1.9/del1A/'
slits,mask=dmost_utils.read_dmost(D+'dmost/dmost_del1A.fits'); j=0
st0=slits.copy()
hdu=fits.open(D+'Science/'+mask['spec1d_filename'][j])
tel=Table.read(glob.glob(D+'dmost/telluric_'+mask['maskname'][j]+'_'+mask['fname'][j]+'*.fits')[0])
for name in ['targ9968_mem','targ10141_mem']:
    a=int(np.where(np.char.strip(np.array(slits['objname']).astype(str))==name)[0][0])
    w,f,iv,sky=dmost_utils.load_spectrum(slits[a],j,hdu); L=dmost_utils.vignetting_limits(slits[a],j,w); w,f,iv=w[L],f[L],iv[L]
    f,iv=dmost_utils.correct_chip_gap(slits['chip_gap_corr'][a,j],slits['chip_gap_b'][a,j],w,f,iv)
    plw,pfl=de.read_best_template(slits['chi2_tfile'][a]); npoly=7 if slits['SN'][a,j]>100 else 5
    dmin=w.min()-20; dmax=w.max()+20; mt=(tel['wave']>dmin)&(tel['wave']<dmax); mp=(plw>dmin-15)&(plw<dmax+15)
    lp=slits['fit_lsf_corr'][a,j]/0.02
    pw,spf=dmost_utils.resample_model(plw[mp],nd.gaussian_filter1d(pfl[mp],lp,truncate=3))
    tw,stl=dmost_utils.resample_model(tel['wave'][mt],nd.gaussian_filter1d(tel['flux'][mt],lp,truncate=3))
    vg=slits['chi2_v'][a]; wg=slits['telluric_w'][a,j]; wg=0 if abs(wg)>40 else wg
    pfit=de.get_poly_fit([vg,wg],w,f,iv,tw,stl,spf,pw,npoly)
    for run,clob in [('sample',1),('read back',0)]:
        t=time.time()
        smp,slits,theta,pfit2=de.run_emcee_single(OUT,slits,mask,j,a,w,f,iv,tw,stl,spf,pw,npoly,pfit,clobber=clob)
        print(f"exposure {name:14s} {run:9s}: v {slits['emcee_v'][a,j]:8.2f} ±{slits['emcee_v_err'][a,j]:.2f}  steps {slits['emcee_nsamp'][a,j]:.0f}  burnin {slits['emcee_burnin'][a,j]:.0f}  converge {slits['emcee_converge'][a,j]:.0f}  good {slits['emcee_good'][a,j]:.0f}  continuum change max {np.max(np.abs(de.faster_polyval(pfit2,w)/de.faster_polyval(pfit,w)-1)):.1e}  ({time.time()-t:.1f}s) | stored {st0['emcee_v'][a,j]:8.2f} ±{st0['emcee_v_err'][a,j]:.2f}", flush=True)
# COADD
a=int(np.where(np.char.strip(np.array(slits['objname']).astype(str))=='targ10141_mem')[0][0])
h=fits.open(D+'collate1d_flex/'+slits['collate1d_filename'][a])
w,f,iv,SN=dmost_utils.load_coadd_collate1d(slits[a],h); L=dmost_utils.vignetting_limits(slits[a],0,w); w,f,iv=w[L],f[L],iv[L]
plw,pfl=dc.read_best_template(slits['chi2_tfile'][a])
dmin=w.min()-20; dmax=w.max()+20; mt=(tel['wave']>dmin)&(tel['wave']<dmax); mp=(plw>dmin-15)&(plw<dmax+15)
lp=np.mean(slits['fit_lsf'][a][slits['fit_lsf'][a]>0])/0.02
pw,spf=dmost_utils.resample_model(plw[mp],nd.gaussian_filter1d(pfl[mp],lp,truncate=3))
tw,stl=dmost_utils.resample_model(tel['wave'][mt],nd.gaussian_filter1d(tel['flux'][mt],lp,truncate=3))
pfit=dc.get_poly_fit([slits['chi2_v'][a],0],w,f,iv,tw,stl,spf,pw,5,None)
t=time.time()
smp,slits,theta,burn,vha,pfit2=dc.run_emcee_single(OUT,slits,mask,a,w,f,iv,tw,stl,spf,pw,5,pfit,clobber=1)
print(f"coadd    targ10141_mem : v {slits['coadd_v'][a]:8.2f} ±{slits['coadd_v_err'][a]:.2f}  steps {slits['coadd_nsamp'][a]:.0f}  burnin {burn}  converge {slits['coadd_converge'][a]:.0f}  good {slits['coadd_good'][a]:.0f}  ({time.time()-t:.1f}s) | stored {st0['coadd_v'][a]:8.2f} ±{st0['coadd_v_err'][a]:.2f}")
