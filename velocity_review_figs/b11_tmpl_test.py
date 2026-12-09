# Compare template selection on del1A coadds: current vs proposed variants (read-only).
import sys, os, glob, time, numpy as np
os.environ.setdefault('DEIMOS_RAW','/Users/marla.geha/Dropbox/DEIMOS/')
sys.path.insert(0,'/Users/marla.geha/claude-projects/dmoster'); sys.path.insert(0,'/Users/marla.geha/claude-projects')
from astropy.io import fits
from astropy.table import Table
import scipy.ndimage as nd
from dmost import dmost_utils
from dmost.core import dmost_chi2_template as ct
mk=sys.argv[1]; nmax=int(sys.argv[2])
D=f'/Users/marla.geha/data_pypeit_v1.9/{mk}/'
slits,mask=dmost_utils.read_dmost(D+f'dmost/dmost_{mk}.fits')
tel=Table.read(sorted(glob.glob(D+'dmost/telluric_*.fits'))[0])
V=np.arange(-800,801,10.)
# CACHE TEMPLATES (ALSO A PROPOSED SPEED-UP)
cache={}
def tmpl(fn):
    if fn not in cache:
        d=fits.open(fn)[1].data; cache[fn]=(np.array(d['flux']).flatten(),np.exp(np.array(d['wave']).flatten()),float(d['teff'][0]),float(d['logg'][0]),float(d['feh'][0]))
    return cache[fn]
def scan(wave,flux,ivar,pf,pw,sig,variant,tell):
    cm,c2=ct.create_chi2_masks(wave); npoly=7
    pix=np.median(np.diff(pw[(pw>8400)&(pw<8700)])) if variant>=1 else 0.02
    lp = sig/0.02 if variant==0 else None
    if variant>=1:   # SMOOTH IN VELOCITY SPACE: sigma in log-lambda pixels at each wavelength ~ use local pixel size
        lp = sig/np.median(np.diff(pw))   # template is log-uniform: use sigma/lambda_ref, lambda_ref = median
        lam_ref=np.median(pw); dln=np.median(np.diff(np.log(pw))); lp=(sig/8500.)/dln   # sigma at CaT in log pixels
    cs=nd.gaussian_filter1d(pf,lp,truncate=3)
    T=1.0
    if variant>=2: T=np.interp(wave,tell['wave'],nd.gaussian_filter1d(tell['flux'],sig/0.02,truncate=3))
    tmp=np.interp(wave,pw,cs)*T
    p,_=ct.fit_continuum(wave,flux,ivar,cm,tmp,npoly)
    chi=[]
    for v in V:
        m=np.interp(wave,pw*np.exp(v/2.997924e5),cs)*T
        chi.append(ct.calc_chi2(flux[c2],wave[c2],ivar[c2],(m*ct.faster_polyval(p,wave))[c2]))
    chi=np.array(chi); i=int(np.argmin(chi)); v0=V[i]
    if variant>=3:   # REFIT CONTINUUM AT v0, LOCAL FINE SCAN, PARABOLIC MINIMUM
        m=np.interp(wave,pw*np.exp(v0/2.997924e5),cs)*T; p,_=ct.fit_continuum(wave,flux,ivar,cm,m,npoly)
        Vf=np.arange(v0-15,v0+15.1,2.5); cf=[]
        for v in Vf:
            m=np.interp(wave,pw*np.exp(v/2.997924e5),cs)*T
            cf.append(ct.calc_chi2(flux[c2],wave[c2],ivar[c2],(m*ct.faster_polyval(p,wave))[c2]))
        cf=np.array(cf); k=int(np.clip(np.argmin(cf),1,len(Vf)-2)); a,b,c=np.polyfit(Vf[k-1:k+2],cf[k-1:k+2],2)
        vb=-b/(2*a) if a>0 else Vf[k]; return vb, np.polyval([a,b,c],vb) if a>0 else cf[k]
    return v0, chi[i]
st=[i for i in range(len(slits)) if dmost_utils.is_good_slit(slits[i],remove_galaxies=1) and slits['collate1d_SN'][i]>5]
st=sorted(st,key=lambda i:-slits['collate1d_SN'][i])
k0=int(sys.argv[3]) if len(sys.argv)>3 else 0; st=st[1:21][k0::5][:nmax]
names=['current','LSF fix','+telluric','+cont/refine']
for i in st:
    o=slits[i]; h=fits.open(D+'collate1d_flex/'+o['collate1d_filename'])
    w,f,iv,SN=dmost_utils.load_coadd_collate1d(o,h); L=dmost_utils.vignetting_limits(o,0,w); w,f,iv=w[L],f[L],iv[L]
    f,iv=dmost_utils.correct_chip_gap(o['chip_gap_corr_collate1d'],np.median(o['chip_gap_b']),w,f,iv)
    sig=np.mean(o['fit_lsf_corr'][o['fit_lsf_corr']>0])
    files,grid=ct.get_stellar_template_files(o['collate1d_SN'])
    out=[]
    for var in range(4):
        best=(1e30,None,None)
        for fn in files:
            pf,pw,te,lg,fe=tmpl(fn); mp=(pw>w.min()-20)&(pw<w.max()+20)
            v,c=scan(w,f,iv,pf[mp],pw[mp],sig,var,tel)
            if c<best[0]: best=(c,v,(te,lg,fe))
        out.append(best)
    vh=mask['vhelio'][0]
    print(f"{mk} {str(o['objname'])[:16]:16s} S/N {o['collate1d_SN']:5.1f} v_final {o['dmost_v']:8.1f} | "+' | '.join(f"{n}: v {b[1]+vh-0.1:7.1f} chi2 {b[0]:6.2f} T{b[2][0]:.0f} g{b[2][1]:.1f} [Fe/H]{b[2][2]:+.1f}" for n,b in zip(names,out)), flush=True)
