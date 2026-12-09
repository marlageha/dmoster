# Rerun selected single-exposure fits in memory (no files written): current start vs pruned walkers vs ML start.
import sys, os, glob, time, numpy as np
os.environ.setdefault('DEIMOS_RAW','/Users/marla.geha/Dropbox/DEIMOS/')
sys.path.insert(0,'/Users/marla.geha/claude-projects/dmoster'); sys.path.insert(0,'/Users/marla.geha/claude-projects')
from astropy.io import fits
from astropy.table import Table
import scipy.ndimage as nd, emcee
from scipy.optimize import minimize
from scipy.stats import kurtosis, skew
from dmost import dmost_utils
from dmost.core import dmost_emcee as de
mk, j, obj = sys.argv[1], int(sys.argv[2]), sys.argv[3]
D=f'/Users/marla.geha/data_pypeit_v1.9/{mk}/'
slits,mask=dmost_utils.read_dmost(D+f'dmost/dmost_{mk}.fits')
a=int(np.where(np.char.strip(np.array(slits['objname']).astype(str))==obj)[0][0])
hdu=fits.open(D+'Science/'+mask['spec1d_filename'][j])
tel=Table.read(glob.glob(D+'dmost/telluric_'+mask['maskname'][j]+'_'+mask['fname'][j]+'*.fits')[0])
wave,flux,ivar,sky=dmost_utils.load_spectrum(slits[a],j,hdu)
L=dmost_utils.vignetting_limits(slits[a],j,wave); wave,flux,ivar=wave[L],flux[L],ivar[L]
flux,ivar=dmost_utils.correct_chip_gap(slits['chip_gap_corr'][a,j],slits['chip_gap_b'][a,j],wave,flux,ivar)
pw,pf=de.read_best_template(slits['chi2_tfile'][a])
mt=(tel['wave']>wave.min()-20)&(tel['wave']<wave.max()+20); mp=(pw>wave.min()-20)&(pw<wave.max()+20)
lp=slits['fit_lsf_corr'][a,j]/0.02
spf=nd.gaussian_filter1d(pf[mp],lp,truncate=3); pwave=pw[mp]; st=nd.gaussian_filter1d(tel['flux'][mt],lp,truncate=3); tw=tel['wave'][mt]
npoly=7 if slits['SN'][a,j]>100 else 5
vh=mask['vhelio'][j]; zp=0.1
v0=slits['chi2_v'][a]; w0=slits['telluric_w'][a,j]; w0=0 if abs(w0)>40 else w0
pfit=de.get_poly_fit([v0,w0],wave,flux,ivar,tw,st,spf,pwave,npoly)
args=(wave,flux,ivar,tw,st,spf,pwave,npoly,pfit)
seed=dmost_utils.emcee_seed(mk,slits['objid'][a],mask['fname'][j])

def run(p0, args):
    rng=np.random.RandomState(seed)
    s=emcee.EnsembleSampler(20,2,de.lnprob_v,args=args); s.random_state=rng.get_state()
    s.run_mcmc(p0,3000,progress=False)
    try: tau=s.get_autocorr_time(tol=0); burn=max(75,int(2*np.max(tau)))
    except Exception: burn=100
    return s,burn
def stats(s,burn,keep=None):
    ch=s.get_chain()[burn:]; lp=s.get_log_prob()[burn:]
    if keep is None: keep=np.ones(ch.shape[1],bool)
    v=ch[:,keep,0].ravel()
    return dict(v=np.median(v)+vh-zp, err=(np.percentile(v,84)-np.percentile(v,16))/2, w=np.median(ch[:,keep,1]), skew=skew(v), kurt=kurtosis(v),
                facc=np.mean(s.acceptance_fraction[keep]), nkeep=int(keep.sum()))
def good(d): return (abs(d['kurt'])<1)&(abs(d['skew'])<1)&(d['facc']>0.69)
def prune(s,burn):
    lp=s.get_log_prob()[burn:]; m=lp.mean(axis=0)
    # DROP WALKERS WHOSE MEAN lnP IS FAR BELOW THE BEST WALKERS (Hou et al. 2012-STYLE)
    return m > np.median(m) - 10.
t0=time.time()
rng=np.random.RandomState(seed); _,_,p0=de.initialize_walkers(v0,w0,rng=rng)
s,burn=run(p0,args); A=stats(s,burn); keep=prune(s,burn); B=stats(s,burn,keep)
lpm=s.get_log_prob()[burn:].mean(axis=0)
# ML START: COARSE v GRID, THEN NELDER-MEAD, REFIT CONTINUUM AT THE OPTIMUM (B4b), SMALL BALL
V=np.arange(-790,791,5.); ll=[de.lnlike_v([v,w0],*args) for v in V]; vg=V[int(np.argmax(ll))]
res=minimize(lambda t:-de.lnprob_v(t,*args),[vg,w0],method='Nelder-Mead',options=dict(xatol=0.05,fatol=0.01))
pfit2=de.get_poly_fit(res.x,wave,flux,ivar,tw,st,spf,pwave,npoly); args2=(wave,flux,ivar,tw,st,spf,pwave,npoly,pfit2)
res=minimize(lambda t:-de.lnprob_v(t,*args2),res.x,method='Nelder-Mead',options=dict(xatol=0.05,fatol=0.01))
rng=np.random.RandomState(seed+1); p1=res.x+rng.randn(20,2)*np.array([1.0,1.0])
s2,burn2=run(p1,args2); Cc=stats(s2,burn2)
fmt=lambda n,d: f"{n:8s} v {d['v']:8.1f} ±{d['err']:5.2f} w {d['w']:6.1f} skew {d['skew']:6.2f} kurt {d['kurt']:7.2f} facc {d['facc']:.2f} walkers {d['nkeep']:2d} good {int(good(d))}"
print(f"== {mk} exp{j} {obj}  S/N {slits['SN'][a,j]:.0f}  stored v {slits['emcee_v'][a,j]:.1f} good {slits['emcee_good'][a,j]}  chi2_v(helio) {v0+vh-zp:.1f}  grid-best v {vg+vh-zp:.1f}  ({time.time()-t0:.0f}s)")
print('   walker mean lnP below best: ', np.round(np.sort(lpm.max()-lpm)[::-1][:5],1))
print('  ',fmt('current',A)); print('  ',fmt('pruned',B)); print('  ',fmt('ML start',Cc))
