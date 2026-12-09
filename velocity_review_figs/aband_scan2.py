# Measure the telluric A-band position in each mask's brightest spectra (per exposure spec1d), to find wavelength-scale offsets.
import sys, os, glob, pickle, numpy as np, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0,'/Users/marla.geha/claude-projects/dmoster')
from astropy.io import fits
from dmost import dmost_utils as du
from multiprocessing import Pool
P='/Users/marla.geha/data_pypeit_v1.9/'
# A-band reference: synthetic step template = transmission dip 7594-7630 (head at 7594)
def aband_shift(w,f,iv):
    q=(w>7350)&(w<7850)&(iv>0)
    if q.sum()<200: return np.nan
    w,f=w[q],f[q]; c=np.polyval(np.polyfit(w,f,2),w); x=f/c
    grid=np.arange(7350,7850,0.5); xi=np.interp(grid,w,x)
    shifts=np.arange(-200,200.5,0.5); ref=lambda s: np.where((grid>7594+s)&(grid<7630+s),0.4,1.0)
    cc=[np.sum((xi-ref(s))**2) for s in shifts]
    return shifts[int(np.argmin(cc))]
def one(mk):
    try:
        s,m=du.read_dmost(P+mk+'/dmost/dmost_'+mk+'.fits')
        out=[]
        sn=np.asarray(s['collate1d_SN'],float); idx=[i for i in np.argsort(-sn) if s['marz_flag'][i]<3 and 10<sn[i]<400][:6]
        for e in range(len(m)):
            h=fits.open(P+mk+'/Science/'+m['spec1d_filename'][e])
            sh=[]
            for i in idx:
                try:
                    w,f,iv,sky=du.load_spectrum(s[i],e,h); sh.append(aband_shift(np.asarray(w,float),np.asarray(f,float),np.asarray(iv,float)))
                except Exception: pass
            sh=np.array([x for x in sh if np.isfinite(x) and abs(x)<195]); med=float(np.median(sh)) if len(sh) else np.nan
            nagree=int(np.sum(np.abs(sh-med)<3)) if len(sh) else 0
            out.append((e,med if nagree>=3 else np.nan,str(m['year'][e]),float(m['mjd'][e]),nagree,len(sh)))
        return mk,out
    except Exception as ex: return mk,repr(ex)[:80]
if __name__=='__main__':
    masks=sorted(set(os.path.basename(os.path.dirname(os.path.dirname(f))) for f in glob.glob(P+'*/dmost/dmost_*.fits')))
    if len(sys.argv)>1: masks=sys.argv[1:]
    with Pool(4) as pool: res=pool.map(one,masks)
    pickle.dump(res,open('aband_scan2.pkl','wb'))
    bad=[(mk,o) for mk,o in res if isinstance(o,list) and any(np.isfinite(x[1]) and abs(x[1])>8 for x in o)]
    err=[(mk,o) for mk,o in res if not isinstance(o,list)]
    print(len(res),'masks;',len(err),'errors;',len(bad),'masks with an exposure whose A-band is off by > 8 A')
    for mk,o in bad: print('  ',mk,[(e,round(x,1),y) for e,x,y,*_ in o])
