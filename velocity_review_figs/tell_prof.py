import sys, os, glob, time, cProfile, pstats, numpy as np
os.environ.setdefault('DEIMOS_RAW','/Users/marla.geha/Dropbox/DEIMOS/')
sys.path.insert(0,'/Users/marla.geha/claude-projects/dmoster'); sys.path.insert(0,'/Users/marla.geha/claude-projects')
import warnings; warnings.filterwarnings('ignore')
from astropy.io import fits
from dmost import dmost_utils as du
from dmost.core import dmost_telluric as dt
D='/Users/marla.geha/data_pypeit_v1.9/del1A/'; s,m=du.read_dmost(D+'dmost/dmost_del1A.fits'); j=0
h=fits.open(D+'Science/'+m['spec1d_filename'][j]); a=22
w,f,iv,sky=du.load_spectrum(s[a],j,h); L=du.vignetting_limits(s[a],j,w); w,f,iv=w[L],f[L],iv[L]; iv=du.mask_bad_pixels(f,iv)
cm,c2=dt.create_tell_masks(w); lp=s['fit_lsf_corr'][a,j]/0.02
tfiles=sorted(glob.glob(os.environ['DEIMOS_RAW']+'/templates/tellurics/telluric_0.02A*fits'))
print('templates',len(tfiles),' data pixels',len(w),' template pixels',len(dt.get_telluric_model(tfiles[0])[0]), ' file size MB',os.path.getsize(tfiles[0])/1e6)
def run():
    return [dt.telluric_marginalize_w(t,w,w.min(),w.max(),f,iv,cm,c2,lp) for t in tfiles]
t=time.time(); cProfile.run('R=run()','prof.out'); print('one star, all templates: %.1f s'%(time.time()-t))
pstats.Stats('prof.out').sort_stats('cumtime').print_stats(14)
