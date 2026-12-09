# Per-window best velocity, coadd vs single spec1d exposure, best template fixed (read-only).
import sys, os, glob, numpy as np
os.environ.setdefault('DEIMOS_RAW','/Users/marla.geha/Dropbox/DEIMOS/')
sys.path.insert(0,'/Users/marla.geha/claude-projects/dmoster'); sys.path.insert(0,'/Users/marla.geha/claude-projects')
from astropy.io import fits
from astropy.table import Table
import scipy.ndimage as nd
from dmost import dmost_utils
from dmost.core import dmost_chi2_template as ct
mk=sys.argv[1]; names=sys.argv[2].split(',')
D=f'/Users/marla.geha/data_pypeit_v1.9/{mk}/'
slits,mask=dmost_utils.read_dmost(D+f'dmost/dmost_{mk}.fits')
tel=Table.read(glob.glob(D+'dmost/telluric_'+mask['maskname'][0]+'_'+mask['fname'][0]+'*.fits')[0])
hdu0=fits.open(D+'Science/'+mask['spec1d_filename'][0])
W=[('6200-6750',6200,6750),('6950-7140',6950,7140),('7350-7550',7350,7550),('7800-8125',7800,8125),('8170-8210',8170,8210),('8350-8875 CaT',8350,8875),
   ('all windows',0,0),('full range',-1,-1)]
def best_v(w,f,iv,pw,pf,lp,tflux,lo,hi,v0):
    cm,c2=ct.create_chi2_masks(w)
    sel = c2 if lo==0 else (np.ones_like(c2) if lo==-1 else (w>lo)&(w<hi))
    cs=nd.gaussian_filter1d(pf,lp,truncate=3)
    mod=lambda v: np.interp(w,pw*np.exp(v/2.997924e5),cs)*tflux
    p,_=ct.fit_continuum(w,f,iv,cm,mod(v0),7); cont=ct.faster_polyval(p,w)
    V=np.arange(v0-60,v0+60.1,1.0)
    chi=np.array([np.sum(((f-mod(v)*cont)**2*iv)[sel]) for v in V])
    k=int(np.clip(np.argmin(chi),1,len(V)-2)); a,b,c=np.polyfit(V[k-1:k+2],chi[k-1:k+2],2)
    vb=-b/(2*a) if a>0 else V[k]
    # 1-sigma from delta chi2 = 1 (raw chi2, ivar-weighted)
    e=1/np.sqrt(a) if a>0 else np.nan
    return vb,e
for name in names:
    i=int(np.where(np.char.strip(np.array(slits['objname']).astype(str))==name)[0][0]); o=slits[i]
    pw,pf,te,lg,fe=dmost_utils.read_template_linear(os.environ['DEIMOS_RAW']+'/templates/pheonix/'+o['chi2_tfile'])
    vfin=o['dmost_v']-np.mean(mask['vhelio'])+0.1
    out={}
    # COADD
    h=fits.open(D+'collate1d_flex/'+o['collate1d_filename'])
    w,f,iv,SN=dmost_utils.load_coadd_collate1d(o,h); L=dmost_utils.vignetting_limits(o,0,w); w,f,iv=w[L],f[L],iv[L]
    f,iv=dmost_utils.correct_chip_gap(o['chip_gap_corr_collate1d'],np.median(o['chip_gap_b']),w,f,iv)
    lp=np.mean(o['fit_lsf_corr'][o['fit_lsf_corr']>0])/0.02
    tf=np.interp(w,tel['wave'],nd.gaussian_filter1d(tel['flux'],lp,truncate=3))
    out['coadd']=[best_v(w,f,iv,pw,pf,lp,tf,lo,hi,vfin) for _,lo,hi in W]
    # SINGLE EXPOSURE 0 (WITH THE EXPOSURE'S w SHIFT APPLIED TO THE TELLURIC, AS IN emcee)
    w,f,iv,sky=dmost_utils.load_spectrum(o,0,hdu0); L=dmost_utils.vignetting_limits(o,0,w); w,f,iv=w[L],f[L],iv[L]
    f,iv=dmost_utils.correct_chip_gap(o['chip_gap_corr'][0],o['chip_gap_b'][0],w,f,iv)
    lp=o['fit_lsf_corr'][0]/0.02
    tf=np.interp(w,tel['wave']+o['emcee_w'][0]*0.02,nd.gaussian_filter1d(tel['flux'],lp,truncate=3))
    out['exp0']=[best_v(w,f,iv,pw,pf,lp,tf,lo,hi,vfin) for _,lo,hi in W]
    print(f"\n{mk} {name}  S/N {o['collate1d_SN']:.0f}  T{te:.0f} g{lg:.1f} {fe:+.1f}  final v_obs {vfin:.1f}  exp0 emcee v_obs {o['emcee_v'][0]-mask['vhelio'][0]+0.1:.1f} w {o['emcee_w'][0]:.1f}")
    print(f"   {'window':14s} {'coadd v - final':>16s} {'exp0 v - final':>16s}")
    for (lab,_,_),c,e in zip(W,out['coadd'],out['exp0']):
        print(f"   {lab:14s} {c[0]-vfin:8.1f} ±{c[1]:4.1f}   {e[0]-vfin:8.1f} ±{e[1]:4.1f}")
