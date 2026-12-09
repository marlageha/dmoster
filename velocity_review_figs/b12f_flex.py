import sys, os, glob, numpy as np
os.environ.setdefault('DEIMOS_RAW','/Users/marla.geha/Dropbox/DEIMOS/')
sys.path.insert(0,'/Users/marla.geha/claude-projects/dmoster'); sys.path.insert(0,'/Users/marla.geha/claude-projects')
from astropy.io import fits
from astropy.table import Table
import scipy.ndimage as nd
from dmost import dmost_utils
from dmost.core import dmost_chi2_template as ct
mk=sys.argv[1]; nstar=int(sys.argv[2])
D=f'/Users/marla.geha/data_pypeit_v1.9/{mk}/'
slits,mask=dmost_utils.read_dmost(D+f'dmost/dmost_{mk}.fits')
tel=Table.read(glob.glob(D+'dmost/telluric_'+mask['maskname'][0]+'_'+mask['fname'][0]+'*.fits')[0])
def bv(w,f,iv,pw,pf,lp,tf,v0):
    cm,c2=ct.create_chi2_masks(w); cs=nd.gaussian_filter1d(pf,lp,truncate=3)
    mod=lambda v: np.interp(w,pw*np.exp(v/2.997924e5),cs)*tf
    p,_=ct.fit_continuum(w,f,iv,cm,mod(v0),7); cont=ct.faster_polyval(p,w)
    V=np.arange(v0-60,v0+60.1,1.0); chi=np.array([np.sum(((f-mod(v)*cont)**2*iv)[c2]) for v in V])
    k=int(np.clip(np.argmin(chi),1,len(V)-2)); a,b,c=np.polyfit(V[k-1:k+2],chi[k-1:k+2],2); return -b/(2*a) if a>0 else V[k]
st=[i for i in range(len(slits)) if dmost_utils.is_good_slit(slits[i],remove_galaxies=1) and slits['collate1d_SN'][i]>20 and slits['dmost_v_err'][i]>0 and slits['coadd_flag'][i]==0]
st=sorted(st,key=lambda i:-slits['collate1d_SN'][i])[:nstar]
r=[]
for i in st:
    o=slits[i]
    pw,pf,te,lg,fe=dmost_utils.read_template_linear(os.environ['DEIMOS_RAW']+'/templates/pheonix/'+o['chi2_tfile'])
    vfin=o['dmost_v']-np.mean(mask['vhelio'])+0.1
    h=fits.open(D+'collate1d_flex/'+o['collate1d_filename']); res=[]
    for flex in [1,0]:
        w,f,iv,SN=dmost_utils.load_coadd_collate1d(o,h,flexure=flex); L=dmost_utils.vignetting_limits(o,0,w); w,f,iv=w[L],f[L],iv[L]
        lp=np.mean(o['fit_lsf_corr'][o['fit_lsf_corr']>0])/0.02
        tf=np.interp(w,tel['wave'],nd.gaussian_filter1d(tel['flux'],lp,truncate=3))
        res.append(bv(w,f,iv,pw,pf,lp,tf,vfin)-vfin)
    # dmost flexure shift at 8500 A (km/s), as applied
    fx=(np.median(o['fit_slope'])*8500+np.median(o['fit_b']))/8500*2.998e5
    r.append((res[0],res[1],fx))
    print(f"{mk} {str(o['objname'])[:16]:16s} S/N {o['collate1d_SN']:6.1f}  coadd-final: with dmost flexure {res[0]:6.1f}  without {res[1]:6.1f}   dmost flexure at 8500 A {fx:6.1f} km/s", flush=True)
r=np.array(r); print(f"rms with {np.sqrt(np.mean(r[:,0]**2)):.1f}  without {np.sqrt(np.mean(r[:,1]**2)):.1f}  corr(with, flexure) {np.corrcoef(r[:,0],r[:,2])[0,1]:.2f}")
