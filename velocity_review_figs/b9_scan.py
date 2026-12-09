# Profile likelihood of the single-exposure model over a wide w range (read-only).
import sys, os, glob, numpy as np
os.environ.setdefault('DEIMOS_RAW','/Users/marla.geha/Dropbox/DEIMOS/')
sys.path.insert(0,'/Users/marla.geha/claude-projects/dmoster'); sys.path.insert(0,'/Users/marla.geha/claude-projects')
from astropy.io import fits
from astropy.table import Table
import scipy.ndimage as nd
from dmost import dmost_utils
from dmost.core import dmost_emcee as de
mask_name=sys.argv[1]; nstar=int(sys.argv[2]) if len(sys.argv)>2 else 4; jexp=int(sys.argv[3]) if len(sys.argv)>3 else 0
D=f'/Users/marla.geha/data_pypeit_v1.9/{mask_name}/'
slits,mask=dmost_utils.read_dmost(glob.glob(D+'dmost/dmost_'+mask_name+'.fits')[0])
hdu=fits.open(D+'Science/'+mask['spec1d_filename'][jexp])
tel=Table.read(glob.glob(D+'dmost/telluric_'+mask['maskname'][jexp]+'_'+mask['fname'][jexp]+'*.fits')[0])
ok=[a for a in range(len(slits)) if dmost_utils.is_good_slit(slits[a],nexp=jexp,remove_galaxies=1) and slits['SN'][a,jexp]>15]
ok=sorted(ok,key=lambda a:-slits['SN'][a,jexp])[:nstar]
W=np.arange(-100,151,2.5)
for a in ok:
    wave,flux,ivar,sky=dmost_utils.load_spectrum(slits[a],jexp,hdu)
    L=dmost_utils.vignetting_limits(slits[a],jexp,wave); wave,flux,ivar=wave[L],flux[L],ivar[L]
    flux,ivar=dmost_utils.correct_chip_gap(slits['chip_gap_corr'][a,jexp],slits['chip_gap_b'][a,jexp],wave,flux,ivar)
    pw,pf=de.read_best_template(slits['chi2_tfile'][a])
    mt=(tel['wave']>wave.min()-20)&(tel['wave']<wave.max()+20); mp=(pw>wave.min()-20)&(pw<wave.max()+20)
    lp=slits['fit_lsf_corr'][a,jexp]/0.02
    spf=nd.gaussian_filter1d(pf[mp],lp,truncate=3); pwave=pw[mp]; st=nd.gaussian_filter1d(tel['flux'][mt],lp,truncate=3); tw=tel['wave'][mt]
    npoly=7 if slits['SN'][a,jexp]>100 else 5
    v0=slits['chi2_v'][a]; V=np.arange(v0-120,v0+121,2.0)
    prof=[];vbest=[]
    for w in W:
        pfit=de.get_poly_fit([v0,w],wave,flux,ivar,tw,st,spf,pwave,npoly)
        ll=np.array([de.lnlike_v([v,w],wave,flux,ivar,tw,st,spf,pwave,npoly,pfit) for v in V])
        prof.append(ll.max()); vbest.append(V[ll.argmax()])
    prof=np.array(prof); vbest=np.array(vbest); i=prof.argmax()
    i40=np.argmin(np.abs(W-40))
    print(f"{mask_name} {slits['objname'][a]:>14s} S/N {slits['SN'][a,jexp]:5.1f}  stored w {slits['emcee_w'][a,jexp]:6.1f} v {slits['emcee_v'][a,jexp]-mask['vhelio'][jexp]:7.1f}"
          f" | best w {W[i]:6.1f} (v_obs {vbest[i]:7.1f})  d(lnL) best - (w=40) {prof[i]-prof[i40]:8.1f}  v_obs at w=40 {vbest[i40]:7.1f}", flush=True)
