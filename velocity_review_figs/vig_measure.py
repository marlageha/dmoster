'''
Empirical vignetting edges. For each slit-exposure: R = smoothed star flux / smoothed
template (chi2_tfile at chi2_v); V = R / median R of unvignetted slits (central detectors)
in the same exposure, normalized to its own middle. Blue (red) edge = where V first reaches
(last stays above) THRESH, scanning from the end.
'''
import sys, os, glob, numpy as np, warnings; warnings.filterwarnings('ignore')
os.environ.setdefault('DEIMOS_RAW','/Users/marla.geha/Dropbox/DEIMOS/')
sys.path.insert(0,'/Users/marla.geha/claude-projects/dmoster'); sys.path.insert(0,'/Users/marla.geha/claude-projects')
import scipy.ndimage as nd
from astropy.io import fits
from dmost import dmost_utils as du
GRID=np.arange(6000,9800,2.0); THRESH=(0.9,0.8,0.5)
CENTRAL=('MSC02','MSC03','MSC06','MSC07')
def dec(d): return d.decode() if isinstance(d,bytes) else d
def tmpl_shape(tfile,v):
    pw,pf,*_=du.read_template_linear(os.environ['DEIMOS_RAW']+'templates/pheonix/'+tfile.strip())
    g=GRID*np.exp(-v/2.997924e5); return np.interp(g,pw[::50],nd.gaussian_filter1d(pf,20/0.02*0+500)[::50])
def measure_mask(mk,SNmin=8):
    P=f'/Users/marla.geha/data_pypeit_v1.9/{mk}/'
    s,m=du.read_dmost(P+f'dmost/dmost_{mk}.fits'); out=[]
    for j in range(m['nexp'][0]):
        try: h=fits.open(P+'Science/'+m['spec1d_filename'][j])
        except Exception: continue
        R={}; meta={}
        for i in range(len(s)):
            x=s[i]; d=x['det'][j]
            if np.ma.is_masked(d) or x['SN'][j]<SNmin or x['serendip']==1 or x['marz_flag']>=2 or len(str(x['chi2_tfile']).strip())<5: continue
            try: w,f,iv,sky=du.load_spectrum(x,j,h)
            except Exception: continue
            w,f=np.asarray(w,float),np.asarray(f,float); o=np.argsort(w); w,f=w[o],f[o]
            fs=nd.median_filter(f,41,mode='nearest'); fs=nd.gaussian_filter1d(fs,10)
            r=np.interp(GRID,w,fs,left=np.nan,right=np.nan)/tmpl_shape(x['chi2_tfile'],x['chi2_v'])
            R[i]=r; meta[i]=(dec(d),float(x['spat_pixpos'][j]),float(w.min()),float(w.max()),float(x['SN'][j]))
        cen=[R[i]/np.nanmedian(R[i][(GRID>7000)&(GRID<8500)]) for i in R if meta[i][0] in CENTRAL]
        if len(cen)<5: continue
        ref=np.nanmedian(np.array(cen),0)
        for i,r in R.items():
            d,xp,w0,w1,sn=meta[i]; V=r/ref; mid=(GRID>w0+500)&(GRID<w1-500)
            if np.sum(np.isfinite(V[mid]))<100: continue
            V=V/np.nanmedian(V[mid]); V=nd.median_filter(np.nan_to_num(V,nan=np.nan),13)
            ok=np.isfinite(V)&(GRID>w0)&(GRID<w1); g=GRID[ok]; v=V[ok]
            row=dict(mask=mk,exp=j,slit=i,obj=str(s['objname'][i]).strip(),det=d,xpos=xp,wmin=w0,wmax=w1,sn=sn)
            for t in THRESH:
                above=v>=t
                # blue: first point from which V stays above t for 100 A; red: last such point
                k=np.where(above)[0]
                if k.size==0: row[f'b{t}']=row[f'r{t}']=np.nan; continue
                run=np.convolve(above,np.ones(50),'valid')==50
                kb=np.where(run)[0]
                row[f'b{t}']=g[kb[0]] if kb.size else np.nan
                row[f'r{t}']=g[kb[-1]+49] if kb.size else np.nan
            L=du.vignetting_limits(s[i],j,np.array([w0,w1]+list(np.linspace(w0,w1,4000))))
            ww=np.linspace(w0,w1,4000); LL=du.vignetting_limits(s[i],j,ww)
            row['cur_b'],row['cur_r']=ww[LL].min(),ww[LL].max()
            out.append(row)
    return out
if __name__=='__main__':
    import pickle
    rows=measure_mask(sys.argv[1])
    for r in rows:
        if r['obj'] in sys.argv[2:] : print(f"{r['obj']} exp{r['exp']+1} {r['det']} xpos {r['xpos']:.0f}: wave {r['wmin']:.0f}-{r['wmax']:.0f} | current {r['cur_b']:.0f}-{r['cur_r']:.0f} | V>=0.9: {r['b0.9']:.0f}-{r['r0.9']:.0f} | V>=0.8: {r['b0.8']:.0f}-{r['r0.8']:.0f}")
    print(len(rows),'slit-exposures measured')
