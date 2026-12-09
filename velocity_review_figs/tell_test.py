import sys, os, glob, numpy as np
os.environ.setdefault('DEIMOS_RAW','/Users/marla.geha/Dropbox/DEIMOS/')
sys.path.insert(0,'/Users/marla.geha/claude-projects/dmoster'); sys.path.insert(0,'/Users/marla.geha/claude-projects')
import warnings; warnings.filterwarnings('ignore')
np.float = float   # TEST HARNESS ONLY: dmost_telluric.parse_tfile uses the removed alias
from multiprocessing import Pool
ROOT='/Users/marla.geha/data_pypeit_v1.9/'
def run(job):
    mk,a,j=job
    from astropy.io import fits
    from dmost import dmost_utils as du
    from dmost.core import dmost_telluric as dt
    s,m=du.read_dmost(ROOT+mk+f'/dmost/dmost_{mk}.fits'); h=fits.open(ROOT+mk+'/Science/'+m['spec1d_filename'][j])
    tfiles=glob.glob(os.environ['DEIMOS_RAW']+'/templates/tellurics/telluric_0.02A*fits')
    w,f,iv,sky=du.load_spectrum(s[a],j,h); L=du.vignetting_limits(s[a],j,w); w,f,iv=w[L],f[L],iv[L]
    cm,c2=dt.create_tell_masks(w); lp=s['fit_lsf_corr'][a,j]/0.02; out=[]
    for use in (0,1):
        ivx=du.mask_bad_pixels(f,iv) if use else iv
        chi=np.zeros(len(tfiles)); h2o=np.zeros(len(tfiles)); o2=np.zeros(len(tfiles)); ww=np.zeros(len(tfiles))
        for k,t in enumerate(tfiles):
            o2[k],h2o[k]=dt.parse_tfile(t); ww[k],chi[k]=dt.telluric_marginalize_w(t,w,w.min(),w.max(),f,ivx,cm,c2,lp)
        n=np.argmin(chi); bo2,_=dt.chi_interp_1d(chi,o2,h2o); bh2o,_=dt.chi_interp_1d(chi,h2o,o2)
        out.append((chi[n],bh2o,bo2,ww[n],int(du.bad_pixels(f,iv).sum()) if use else 0))
    return mk,str(s['objname'][a]).strip(),float(s['SN'][a,j]),out
if __name__=='__main__':
    sys.path.insert(0,'/Users/marla.geha/claude-projects/dmoster'); sys.path.insert(0,'/Users/marla.geha/claude-projects')
    from dmost import dmost_utils as du
    jobs=[]
    for mk,nsel in [('del1A',4),('7089l2',4),('7078l1B',4)]:
        s,m=du.read_dmost(ROOT+mk+f'/dmost/dmost_{mk}.fits'); j=int(np.argmax([np.sum(s['SN'][:,k]>0) for k in range(m['nexp'][0])]))
        c=[a for a in range(len(s)) if 30<s['SN'][a,j]<155 and du.is_good_slit(s[a],nexp=j,remove_seredips=1,remove_galaxies=1)]
        c=sorted(c,key=lambda a:-s['telluric_chi2'][a,j])[:nsel] if mk!='del1A' else c[:nsel]   # GC: worst stored chi2
        jobs+=[(mk,a,j) for a in c]
    with Pool(12) as P: res=P.map(run,jobs,chunksize=1)
    for mk,name,sn,(A,B) in res:
        print(f"{mk:8s} {name[:12]:12s} S/N {sn:5.0f} | no mask: chi2 {A[0]:10.2f} h2o {A[1]:6.1f} o2 {A[2]:5.2f} w {A[3]:6.1f} | mask ({B[4]:3d} px): chi2 {B[0]:7.2f} h2o {B[1]:6.1f} o2 {B[2]:5.2f} w {B[3]:6.1f} | passes chi2<35: {A[0]<35} -> {B[0]<35}")
