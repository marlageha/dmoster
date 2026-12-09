# Median coadd flux of every slit that reaches the template stage (production), to find negative-continuum spectra.
import sys, os, glob, pickle, numpy as np, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0,'/Users/marla.geha/claude-projects/dmoster')
from astropy.io import fits
from dmost import dmost_utils as du
from dmost.core.dmost_chi2_template import create_chi2_masks
from dmost.combine.dmost_combine_masks import deimos_google, good_redux
from multiprocessing import Pool
P='/Users/marla.geha/data_pypeit_v1.9/'
def one(mk):
    out=[]
    try:
        s,m=du.read_dmost(P+mk+'/dmost/dmost_'+mk+'.fits')
    except Exception as e: return mk,repr(e)[:80]
    for i,obj in enumerate(s):
        try:
            if not (du.is_good_slit(obj,remove_galaxies=1) and obj['collate1d_SN']>1.5): continue
            h=fits.open(P+mk+'/collate1d_flex/'+obj['collate1d_filename'])
            w,f,iv,sn=du.load_coadd_collate1d(obj,h); lim=du.vignetting_limits(obj,0,w)
            w,f,iv=np.asarray(w)[lim],np.asarray(f)[lim],np.asarray(iv)[lim]
            _,cm=create_chi2_masks(w); g=cm&(iv>0)
            med=float(np.median(f[g])) if g.sum()>100 else np.nan
            err=float(np.median(1/np.sqrt(iv[g]))) if g.sum()>100 else np.nan
            out.append(dict(mask=mk,slit=i,obj=str(obj['objname']),ra=float(obj['RA']),dec=float(obj['DEC']),sn=float(obj['collate1d_SN']),
                med=med,err=err,v=float(obj['dmost_v']),verr=float(obj['dmost_v_err']),nexp=int(obj['v_nexp']),coadd_flag=int(obj['coadd_flag']),
                teff=float(obj['chi2_teff']),serendip=int(obj['serendip']),marz=int(obj['marz_flag'])))
        except Exception: pass
    return mk,out
if __name__=='__main__':
    o,ml=deimos_google()
    names=[str(r['MaskName']).strip() for r in ml if good_redux(r['pypeit_redux'])]
    names=[n for n in names if os.path.exists(P+n+'/dmost/dmost_'+n+'.fits')]
    print(len(names),'Y/Y9 masks with dmost files',flush=True)
    with Pool(5) as pool: res=pool.map(one,names,chunksize=4)
    rows=[r for mk,o in res if isinstance(o,list) for r in o]
    pickle.dump(rows,open('negflux_rows.pkl','wb'))
    print(len(rows),'slits scanned; errors:',[mk for mk,o in res if not isinstance(o,list)][:10])
