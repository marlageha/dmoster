# S2 test: fixed 3000 steps vs pre-run + continuum refit (B4b) + adaptive stopping. In memory only.
import sys, os, glob, time, numpy as np
os.environ.setdefault('DEIMOS_RAW','/Users/marla.geha/Dropbox/DEIMOS/')
sys.path.insert(0,'/Users/marla.geha/claude-projects/dmoster'); sys.path.insert(0,'/Users/marla.geha/claude-projects')
from astropy.io import fits
from astropy.table import Table
import scipy.ndimage as nd, emcee
from scipy.stats import kurtosis, skew
from dmost import dmost_utils
from dmost.core import dmost_emcee as de
mk=sys.argv[1]; j=int(sys.argv[2]); idx=[int(x) for x in sys.argv[3].split(',')]
D=f'/Users/marla.geha/data_pypeit_v1.9/{mk}/'
slits,mask=dmost_utils.read_dmost(D+f'dmost/dmost_{mk}.fits')
hdu=fits.open(D+'Science/'+mask['spec1d_filename'][j])
tel=Table.read(glob.glob(D+'dmost/telluric_'+mask['maskname'][j]+'_'+mask['fname'][j]+'*.fits')[0])
vh=mask['vhelio'][j]; zp=dmost_utils.VELOCITY_ZP
def summarize(s,burn):
    ch=s.get_chain()[burn:,:,0].ravel(); v=np.median(ch); e=(np.percentile(ch,84)-np.percentile(ch,16))/2
    return v+vh-zp, e, dmost_utils.emcee_is_good(skew(ch),kurtosis(ch),np.mean(s.acceptance_fraction),e)
def tau_of(s):
    try: return np.max(s.get_autocorr_time(tol=0))
    except Exception: return np.nan
for a in idx:
    w,f,iv,sky=dmost_utils.load_spectrum(slits[a],j,hdu); L=dmost_utils.vignetting_limits(slits[a],j,w); w,f,iv=w[L],f[L],iv[L]
    f,iv=dmost_utils.correct_chip_gap(slits['chip_gap_corr'][a,j],slits['chip_gap_b'][a,j],w,f,iv)
    plw,pfl=de.read_best_template(slits['chi2_tfile'][a]); npoly=7 if slits['SN'][a,j]>100 else 5
    dmin=w.min()-20; dmax=w.max()+20; mt=(tel['wave']>dmin)&(tel['wave']<dmax); mp=(plw>dmin-15)&(plw<dmax+15)
    lp=slits['fit_lsf_corr'][a,j]/0.02
    pw,spf=dmost_utils.resample_model(plw[mp],nd.gaussian_filter1d(pfl[mp],lp,truncate=3))
    tw,stl=dmost_utils.resample_model(tel['wave'][mt],nd.gaussian_filter1d(tel['flux'][mt],lp,truncate=3))
    vg=slits['chi2_v'][a]; wg=slits['telluric_w'][a,j]; wg=0 if abs(wg)>40 else wg
    pfit=de.get_poly_fit([vg,wg],w,f,iv,tw,stl,spf,pw,npoly)
    seed=dmost_utils.emcee_seed(mk,slits['objid'][a],mask['fname'][j])
    # CURRENT: 3000 FIXED STEPS
    rng=np.random.RandomState(seed); _,_,p0=de.initialize_walkers(vg,wg,rng=rng)
    s=emcee.EnsembleSampler(20,2,de.lnprob_v,args=(w,f,iv,tw,stl,spf,pw,npoly,pfit)); s.random_state=rng.get_state()
    t=time.time(); s.run_mcmc(p0,3000,progress=False); tA=time.time()-t
    tauA=tau_of(s); A=summarize(s,max(75,int(2*tauA)))
    # NEW: 300-STEP PRE-RUN, CONTINUUM REFIT AT MEDIAN (B4b), ADAPTIVE CHUNKS
    rng=np.random.RandomState(seed); _,_,p0=de.initialize_walkers(vg,wg,rng=rng)
    t=time.time()
    s1=emcee.EnsembleSampler(20,2,de.lnprob_v,args=(w,f,iv,tw,stl,spf,pw,npoly,pfit)); s1.random_state=rng.get_state()
    s1.run_mcmc(p0,300,progress=False)
    th=np.median(s1.get_chain()[150:].reshape(-1,2),axis=0)
    pfit2=de.get_poly_fit(th,w,f,iv,tw,stl,spf,pw,npoly)
    s2=emcee.EnsembleSampler(20,2,de.lnprob_v,args=(w,f,iv,tw,stl,spf,pw,npoly,pfit2)); s2.random_state=s1.random_state
    pos=s1.get_chain()[-1]; old=np.inf; n=0
    while True:
        pos=s2.run_mcmc(pos,250,progress=False); n+=250
        tau=tau_of(s2)
        if n>=1000 and np.isfinite(tau) and n>=50*tau and abs(old-tau)/tau<0.05: break
        if n>=5000: break
        old=tau
    tB=time.time()-t
    B=summarize(s2,max(50,int(2*tau)))
    print(f"{mk} {str(slits['objname'][a])[:15]:15s} S/N {slits['SN'][a,j]:6.1f} | fixed 3000: v {A[0]:8.2f} ±{A[1]:5.2f} tau {tauA:4.1f} good {A[2]} {tA:4.1f}s | adaptive: steps 300+{n} v {B[0]:8.2f} ±{B[1]:5.2f} tau {tau:4.1f} good {B[2]} {tB:4.1f}s | dv {B[0]-A[0]:+.2f} = {abs(B[0]-A[0])/A[1]:.2f} sigma", flush=True)
