import sys, os, glob, time, pickle, numpy as np
os.environ.setdefault('DEIMOS_RAW','/Users/marla.geha/Dropbox/DEIMOS/')
sys.path.insert(0,'/Users/marla.geha/claude-projects/dmoster'); sys.path.insert(0,'/Users/marla.geha/claude-projects')
import warnings; warnings.filterwarnings('ignore')
import matplotlib; matplotlib.use('Agg')
from astropy.io import fits
from astropy.table import Table
from dmost import dmost_utils as du
from dmost.core import dmost_emcee as de, dmost_coadd_emcee as dc
if __name__=='__main__':
    ncpu=int(sys.argv[1]); D=f'/private/tmp/claude-502/s/714113739337/scratchpad/vreview/s4/run{ncpu}/'
    slits,mask=du.read_dmost('/Users/marla.geha/data_pypeit_v1.9/scl6/dmost/dmost_scl6.fits')
    slits=slits[:30]
    # make two slits need a coadd (no good exposure) so the coadd path is exercised
    slits['emcee_good'][3,:]=0; slits['emcee_good'][7,:]=0
    hdu=fits.open('/Users/marla.geha/data_pypeit_v1.9/scl6/Science/'+mask['spec1d_filename'][0])
    tel=Table.read(glob.glob(D+'dmost/telluric_scl6_'+mask['fname'][0]+'*.fits')[0])
    t=time.time(); slits=de.emcee_allslits(D,slits,mask,0,hdu,tel,1.5,clobber=1,ncpu=ncpu); te=time.time()-t
    # keep exposure results, then reset good flags for the coadd test on slits 3, 7 only
    keep=slits.copy(); slits['emcee_good'][:,:]=1; slits['emcee_good'][3,:]=0; slits['emcee_good'][7,:]=0
    t=time.time(); slits,mask=dc.run_coadd_emcee(D,slits,mask,None,clobber=1,ncpu=ncpu); tc=time.time()-t
    pickle.dump(dict(exp=keep,coadd=slits,te=te,tc=tc),open(D+'result.pkl','wb'))
    print(f'ncpu {ncpu}: exposure stage {te:.0f} s, coadd stage {tc:.0f} s')
