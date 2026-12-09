import sys, os, glob, numpy as np
os.environ.setdefault('DEIMOS_RAW','/Users/marla.geha/Dropbox/DEIMOS/')
sys.path.insert(0,'/Users/marla.geha/claude-projects/dmoster'); sys.path.insert(0,'/Users/marla.geha/claude-projects')
from astropy.io import fits
from astropy.table import Table
import scipy.ndimage as nd
from dmost import dmost_utils
from dmost.core import dmost_chi2_template as c
D='/Users/marla.geha/data_pypeit_v1.9/scl6/'; RAW=os.environ['DEIMOS_RAW']
slits,mask=dmost_utils.read_dmost(D+'dmost/dmost_scl6.fits'); i=44; o=slits[i]
h=fits.open(D+'collate1d_flex/'+o['collate1d_filename'])
w,f,iv,SN=dmost_utils.load_coadd_collate1d(o,h); L=dmost_utils.vignetting_limits(o,0,w); w,f,iv=w[L],f[L],iv[L]
f,iv=dmost_utils.correct_chip_gap(o['chip_gap_corr_collate1d'],np.median(o['chip_gap_b']),w,f,iv)
lp=np.mean(o['fit_lsf_corr'][o['fit_lsf_corr']>0])/0.02
tel=Table.read(glob.glob(D+'dmost/telluric_scl6_'+mask['fname'][0]+'*.fits')[0])
tf=np.interp(w,tel['wave'],nd.gaussian_filter1d(tel['flux'],lp,truncate=3))
cm,c2=c.create_chi2_masks(w)
wins={'6200-6750 (Ha)':(6200,6750),'6950-7140':(6950,7140),'7350-7550':(7350,7550),'7800-8125':(7800,8125),'8170-8210 (Na)':(8170,8210),'8350-8875 (CaT)':(8350,8875)}
vr=np.arange(-800,801,10)
np.save('scl6_spec.npy',np.array([w,f,iv,tf]))
for tfile in ['grid2/dmost_lte_7000_5.0_-2.0_.fits','grid2/dmost_lte_4500_1.0_-2.0_.fits','grid2/dmost_lte_5000_1.0_-2.0_.fits']:
    pw,pf,*_=dmost_utils.read_template_linear(RAW+'templates/pheonix/'+tfile)
    conv=nd.gaussian_filter1d(pf,lp,truncate=3)
    def chi(v,mask_):
        m=np.interp(w,pw*np.exp(v/2.997924e5),conv)*tf
        p,_=c.fit_continuum(w,f,iv,cm,m,5); mm=m*c.faster_polyval(p,w)
        return np.sum(((f-mm)**2*iv)[mask_])/mask_.sum()
    tot=np.array([chi(v,c2) for v in vr])
    print(tfile, ' best v %.0f chi2 %.3f | chi2 at -430: %.3f, at +100: %.3f'%(vr[tot.argmin()],tot.min(),tot[vr==-430][0],tot[vr==100][0]))
    for k,(a,b) in wins.items():
        mm_=c2&(w>a)&(w<b)
        if mm_.sum()==0: continue
        cc=np.array([chi(v,mm_) for v in vr]); print(f'   {k:16s} best v {vr[cc.argmin()]:5.0f}  chi2(-430) {cc[vr==-430][0]:.3f}  chi2(+100) {cc[vr==100][0]:.3f}  min {cc.min():.3f}')
