import sys, os, glob, pickle, numpy as np, warnings; warnings.filterwarnings('ignore')
os.environ.setdefault('DEIMOS_RAW','/Users/marla.geha/Dropbox/DEIMOS/')
sys.path.insert(0,'/Users/marla.geha/claude-projects/dmoster'); sys.path.insert(0,'/Users/marla.geha/claude-projects')
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from astropy.io import fits
from astropy.table import Table
import scipy.ndimage as nd
from dmost import dmost_utils as du
from dmost.core import dmost_chi2_template as ct
OUT='/private/tmp/claude-502/s/714113739337/scratchpad/vreview/b16/'; FIG='/Users/marla.geha/claude-projects/dmoster/velocity_review_figs/'; P='/Users/marla.geha/data_pypeit_v1.9/'
def load(x):
    s,m=du.read_dmost(P+x['mask']+'/dmost/dmost_'+x['mask']+'.fits'); obj=s[x['slit']]
    h=fits.open(P+x['mask']+'/collate1d_flex/'+obj['collate1d_filename'])
    w,f,iv,SN=du.load_coadd_collate1d(obj,h); L=du.vignetting_limits(obj,0,w); w,f,iv=w[L],f[L],iv[L]
    f,iv=du.correct_chip_gap(obj['chip_gap_corr_collate1d'],np.median(obj['chip_gap_b']),w,f,iv)
    w,f,iv=[np.asarray(z,float) for z in (w,f,iv)]; iv=du.mask_bad_pixels(f,iv)
    lp=np.mean(obj['fit_lsf_corr'][obj['fit_lsf_corr']>0])/0.02
    tf=glob.glob(P+x['mask']+'/dmost/telluric_'+m['maskname'][0]+'_'+m['fname'][0]+'*.fits'); tflux=np.ones_like(w)
    if tf: tel=Table.read(tf[0]); tflux=np.interp(w,tel['wave'],nd.gaussian_filter1d(tel['flux'],lp,truncate=3))
    return w,f,iv,lp,tflux,obj
def model(w,f,iv,lp,tflux,tfile,v,npoly):
    pw,pf,*_=du.read_template_linear(os.environ['DEIMOS_RAW']+'templates/pheonix/'+tfile)
    mm=np.interp(w,pw*np.exp(v/2.997924e5),nd.gaussian_filter1d(pf,lp,truncate=3))*tflux
    cm,c2=ct.create_chi2_masks(w); p,_=ct.fit_continuum(w,f,iv,cm,mm,npoly); return mm*ct.faster_polyval(p,w)
