import sys, os, glob, time, numpy as np
os.environ.setdefault('DEIMOS_RAW','/Users/marla.geha/Dropbox/DEIMOS/')
sys.path.insert(0,'/Users/marla.geha/claude-projects/dmoster'); sys.path.insert(0,'/Users/marla.geha/claude-projects')
from astropy.io import fits
from astropy.table import Table
import scipy.ndimage as nd
from scipy.optimize import minimize
from dmost import dmost_utils
from dmost.core import dmost_emcee as de
from numpy.core.multiarray import interp as ci
D='/Users/marla.geha/data_pypeit_v1.9/del1A/'
slits,mask=dmost_utils.read_dmost(D+'dmost/dmost_del1A.fits'); j=0
hdu=fits.open(D+'Science/'+mask['spec1d_filename'][j])
tel=Table.read(glob.glob(D+'dmost/telluric_'+mask['maskname'][j]+'_'+mask['fname'][j]+'*.fits')[0])
def direct(theta,wave,flux,ivar,twave,tflux,pflux,pwave,npoly,pfit):
    lam = wave - theta[1]*0.02
    return ci(lam,twave,tflux) * ci(lam*np.exp(-theta[0]/2.997924e5),pwave,pflux) * de.faster_polyval(pfit,wave)
for name in ['targ9968_mem','targ1655_align','targ1197_align']:
    a=int(np.where(np.char.strip(np.array(slits['objname']).astype(str))==name)[0][0])
    w,f,iv,sky=dmost_utils.load_spectrum(slits[a],j,hdu); L=dmost_utils.vignetting_limits(slits[a],j,w); w,f,iv=w[L],f[L],iv[L]
    f,iv=dmost_utils.correct_chip_gap(slits['chip_gap_corr'][a,j],slits['chip_gap_b'][a,j],w,f,iv)
    pw,pf=de.read_best_template(slits['chi2_tfile'][a])
    mt=(tel['wave']>w.min()-20)&(tel['wave']<w.max()+20); mp=(pw>w.min()-20)&(pw<w.max()+20)
    lp=slits['fit_lsf_corr'][a,j]/0.02
    spf=nd.gaussian_filter1d(pf[mp],lp,truncate=3).astype(float); pwave=pw[mp]; st=nd.gaussian_filter1d(tel['flux'][mt],lp,truncate=3); tw=tel['wave'][mt]
    v0=slits['emcee_v'][a,j]-mask['vhelio'][j]+0.1; w0=slits['emcee_w'][a,j]
    pfit=de.get_poly_fit([v0,w0],w,f,iv,tw,st,spf,pwave,5)
    args=(w,f,iv,tw,st,spf,pwave,5,pfit)
    th=[v0,w0]
    m1=de.mk_single_model(th,*args); m2=direct(th,*args)
    N=300
    t=time.perf_counter(); [de.lnlike_v(th,*args) for _ in range(N)]; t1=(time.perf_counter()-t)/N
    t=time.perf_counter(); [-0.5*np.sum((f-direct(th,*args))**2*iv) for _ in range(N)]; t2=(time.perf_counter()-t)/N
    o1=minimize(lambda t_:-de.lnlike_v(t_,*args),th,method='Nelder-Mead',options=dict(xatol=0.01,fatol=0.01))
    o2=minimize(lambda t_:0.5*np.sum((f-direct(t_,*args))**2*iv),th,method='Nelder-Mead',options=dict(xatol=0.01,fatol=0.01))
    print(f"{name:15s} n_data {len(w)} n_grid {len(tw)} | per call: current {1e3*t1:.2f} ms, direct {1e3*t2:.3f} ms, speed-up {t1/t2:.0f}x | max|model diff|/median model {np.max(np.abs(m1-m2))/np.median(m1):.1e} | best v: {o1.x[0]:.3f} vs {o2.x[0]:.3f} km/s, w {o1.x[1]:.3f} vs {o2.x[1]:.3f}")
    print('--- dtypes and variants on the last star')
    print('tflux dtype',st.dtype,' pflux dtype',spf.dtype,' twave',tw.dtype,' pwave',pwave.dtype)
    st64=np.ascontiguousarray(st,dtype=float); spf64=np.ascontiguousarray(spf,dtype=float); tw64=np.ascontiguousarray(tw,dtype=float); pw64=np.ascontiguousarray(pwave,dtype=float)
    args64=(w,f,iv,tw64,st64,spf64,pw64,5,pfit)
    def T(fn,N=300):
        t=time.perf_counter(); [fn() for _ in range(N)]; return 1e3*(time.perf_counter()-t)/N
    print('current, float64 inputs: %.3f ms'%T(lambda: de.lnlike_v(th,*args64)))
    print('direct,  float64 inputs: %.3f ms'%T(lambda: -0.5*np.sum((f-direct(th,*args64))**2*iv)))
    # COARSER GRID AFTER SMOOTHING: 0.1 A (sigma ~0.4 A = 4 pixels)
    for step in [0.05,0.1]:
        g=np.arange(tw64[0],tw64[-1],step); tc=np.interp(g,tw64,st64); pc=np.interp(g,pw64,spf64)
        a2=(w,f,iv,g,tc,pc,g,5,pfit)
        o=minimize(lambda t_:0.5*np.sum((f-direct(t_,*a2))**2*iv),th,method='Nelder-Mead',options=dict(xatol=0.01,fatol=0.01))
        print(f'direct on {step} A grid: %.3f ms   best v {o.x[0]:.3f} w {o.x[1]:.3f}'%T(lambda: -0.5*np.sum((f-direct(th,*a2))**2*iv)))
