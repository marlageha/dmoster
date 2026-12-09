import sys, os, glob, pickle, numpy as np
os.environ.setdefault('DEIMOS_RAW','/Users/marla.geha/Dropbox/DEIMOS/')
sys.path.insert(0,'/Users/marla.geha/claude-projects/dmoster'); sys.path.insert(0,'/Users/marla.geha/claude-projects')
import warnings; warnings.filterwarnings('ignore')
from multiprocessing import Pool
ROOT='/Users/marla.geha/data_pypeit_v1.9/'; OUT='/private/tmp/claude-502/s/714113739337/scratchpad/vreview/emask_run/'
def run(job):
    mk,name,j,tfile,vguess,usemask=job
    from astropy.io import fits
    from astropy.table import Table
    import scipy.ndimage as nd
    from dmost import dmost_utils as du
    from dmost.core import dmost_emcee as de
    slits,mask=du.read_dmost(ROOT+mk+f'/dmost/dmost_{mk}.fits')
    a=[k for k in range(len(slits)) if str(slits['objname'][k]).strip()==name][0]
    slits['chi2_tfile'][a]=tfile; slits['chi2_v'][a]=vguess
    out=OUT+f'{mk}_{name}_{j}_{usemask}/'; os.makedirs(out+'emcee',exist_ok=True)   # own chain file per job
    hdu=fits.open(ROOT+mk+'/Science/'+mask['spec1d_filename'][j])
    tel=Table.read(glob.glob(ROOT+mk+'/dmost/telluric_'+mk+'_'+mask['fname'][j]+'*.fits')[0])
    w,f,iv,sky=du.load_spectrum(slits[a],j,hdu); L=du.vignetting_limits(slits[a],j,w); w,f,iv=w[L],f[L],iv[L]
    f,iv=du.correct_chip_gap(slits['chip_gap_corr'][a,j],slits['chip_gap_b'][a,j],w,f,iv)
    nb=0
    if usemask: nb=int(du.bad_pixels(f,iv).sum()); iv=du.mask_bad_pixels(f,iv)
    plw,pfl=de.read_best_template(tfile); npoly=7 if slits['SN'][a,j]>100 else 5
    dmin=w.min()-20; dmax=w.max()+20; mt=(tel['wave']>dmin)&(tel['wave']<dmax); mp=(plw>dmin-15)&(plw<dmax+15)
    lp=slits['fit_lsf_corr'][a,j]/0.02
    pw,spf=du.resample_model(plw[mp],nd.gaussian_filter1d(pfl[mp],lp,truncate=3))
    tw,stl=du.resample_model(tel['wave'][mt],nd.gaussian_filter1d(tel['flux'][mt],lp,truncate=3))
    wg=slits['telluric_w'][a,j]; wg=0 if abs(wg)>40 else wg
    pfit=de.get_poly_fit([vguess,wg],w,f,iv,tw,stl,spf,pw,npoly)
    smp,slits,theta,_=de.run_emcee_single(out,slits,mask,j,a,w,f,iv,tw,stl,spf,pw,npoly,pfit,clobber=1)
    return job,nb,float(slits['emcee_v'][a,j]),float(slits['emcee_v_err'][a,j]),int(slits['emcee_good'][a,j]),float(slits['emcee_f_acc'][a,j]),float(slits['emcee_w'][a,j])
if __name__=='__main__':
    T6='grid2/dmost_lte_6000_5.0_-0.5_.fits'
    jobs=[('scl6','1011179',j,T6,98.0,m) for j in range(3) for m in (0,1)]
    jobs+=pickle.load(open('emask_extra.pkl','rb'))
    with Pool(12) as P: res=P.map(run,jobs,chunksize=1)
    for job,nb,v,e,g,fa,w in res:
        print(f"{job[0]:8s} {job[1]:12s} exp {job[2]+1} mask {job[5]} (pixels {nb:3d}): v_helio {v:8.2f} ± {e:6.2f}  w {w:7.1f}  f_acc {fa:.2f}  good {g}")
