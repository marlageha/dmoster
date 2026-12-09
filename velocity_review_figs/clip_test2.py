import sys, os, glob, pickle, time, numpy as np
os.environ.setdefault('DEIMOS_RAW','/Users/marla.geha/Dropbox/DEIMOS/')
sys.path.insert(0,'/Users/marla.geha/claude-projects/dmoster'); sys.path.insert(0,'/Users/marla.geha/claude-projects'); sys.path.insert(0,'/private/tmp/claude-502/s/714113739337/scratchpad/vreview')
import warnings; warnings.filterwarnings('ignore')
from multiprocessing import Pool
ROOT='/Users/marla.geha/data_pypeit_v1.9/'
def run(job):
    mk,ii=job
    import matplotlib; matplotlib.use('Agg')
    from astropy.io import fits
    from astropy.table import Table
    import scipy.ndimage as nd
    from dmost import dmost_utils as du
    from dmost.core import dmost_chi2_template as c
    from badpix import bad_pixels
    try:
        slits,mask=du.read_dmost(ROOT+mk+f'/dmost/dmost_{mk}.fits'); o=slits[ii]
        h=fits.open(ROOT+mk+'/collate1d_flex/'+o['collate1d_filename'])
        w,f,iv,SN=du.load_coadd_collate1d(o,h); L=du.vignetting_limits(o,0,w); w,f,iv=w[L],f[L],iv[L]
        f,iv=du.correct_chip_gap(o['chip_gap_corr_collate1d'],np.median(o['chip_gap_b']),w,f,iv)
        w,f,iv=[np.asarray(x,np.float64) for x in (w,f,iv)]
        lp=np.mean(o['fit_lsf_corr'][o['fit_lsf_corr']>0])/0.02
        tel=Table.read(glob.glob(ROOT+mk+'/dmost/telluric_'+mask['maskname'][0]+'_'+mask['fname'][0]+'*.fits')[0])
        tf=np.interp(w,tel['wave'],nd.gaussian_filter1d(tel['flux'],lp,truncate=3))
        vr=np.arange(-800,801,10); out={}
        def solve(ivx):
            ff,r,_=c.chi2_best_template(slits[ii],w,f,ivx,lp,vr,None,plot=0,tflux=tf)
            return ff,(float(r['chi2_v']),float(r['chi2_tchi2']),float(r['chi2_teff']),float(r['chi2_logg']),float(r['chi2_feh']))
        _,out['none']=solve(iv)
        b=bad_pixels(f,iv); iv1=iv.copy(); iv1[b]=0; out['nbad']=int(b.sum())
        ff,out['bad']=solve(iv1)
        npoly=7 if o['collate1d_SN']>100 else 5
        m=c.single_stellar_template(ff,w,f,iv1,lp,out['bad'][0],npoly,tflux=tf)
        cl=np.abs((f-m)*np.sqrt(iv1))>5; iv2=iv1.copy(); iv2[cl]=0; out['nclip']=int(cl.sum())
        _,out['clip']=solve(iv2)
    except Exception as e:
        out={'err':repr(e)}
    return mk,ii,out
if __name__=='__main__':
    jobs=pickle.load(open(sys.argv[1],'rb'))
    with Pool(15) as P: res=P.map(run,jobs,chunksize=1)
    pickle.dump(res,open(sys.argv[2],'wb'))
