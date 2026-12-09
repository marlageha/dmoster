import sys, os, time, importlib.util, numpy as np
os.environ.setdefault('DEIMOS_RAW','/Users/marla.geha/Dropbox/DEIMOS/')
sys.path.insert(0,'/Users/marla.geha/claude-projects/dmoster'); sys.path.insert(0,'/Users/marla.geha/claude-projects')
import warnings; warnings.filterwarnings('ignore')
import matplotlib; matplotlib.use('Agg')
from astropy.io import fits
from dmost import dmost_utils as du
from dmost.core import dmost_telluric as new
if __name__=='__main__':
    spec=importlib.util.spec_from_file_location('old_t','dmost_telluric_before_T1.py'); old=importlib.util.module_from_spec(spec); spec.loader.exec_module(old)
    D='/Users/marla.geha/data_pypeit_v1.9/del1A/'; OUT='/private/tmp/claude-502/s/714113739337/scratchpad/vreview/t1/'
    s0,m=du.read_dmost(D+'dmost/dmost_del1A.fits'); s0=s0[:30]
    h=fits.open(D+'Science/'+m['spec1d_filename'][0]); log=open(OUT+'log.txt','a')
    cols=['telluric_o2','telluric_h2o','telluric_o2_err','telluric_h2o_err','telluric_w','telluric_chi2']
    R={}
    for lab,mod,kw in [('before T1',old,{}),('T1 ncpu=1',new,{'ncpu':1}),('T1 ncpu=6',new,{'ncpu':6})]:
        s=s0.copy()
        for c in cols: s[c][:,0]=-1
        t=time.time(); s=mod.run_telluric_allslits(OUT,s,m,0,h,log,**kw); R[lab]=(s,time.time()-t)
    nfit=int(np.sum(R['before T1'][0]['telluric_chi2'][:,0]!=-1))
    for lab,(s,t) in R.items():
        diff={c:float(np.max(np.abs(s[c][:,0]-R['before T1'][0][c][:,0]))) for c in cols}
        print(f'{lab:10s}: {t:6.1f} s for {nfit} stars ({t/nfit:.2f} s/star) | max |difference| from before: {diff}')
