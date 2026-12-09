import sys, os, glob, numpy as np
os.environ.setdefault('DEIMOS_RAW','/Users/marla.geha/Dropbox/DEIMOS/')
sys.path.insert(0,'/Users/marla.geha/claude-projects/dmoster'); sys.path.insert(0,'/Users/marla.geha/claude-projects')
import matplotlib; matplotlib.use('Agg'); import matplotlib.backends.backend_pdf
from dmost import dmost_utils
from dmost.core import dmost_chi2_template as c
D='/Users/marla.geha/data_pypeit_v1.9/scl6/'
slits,mask=dmost_utils.read_dmost(D+'dmost/dmost_scl6.fits'); i=44
w,f,iv,tf=np.load('scl6_spec.npy'); lp=np.mean(slits['fit_lsf_corr'][i][slits['fit_lsf_corr'][i]>0])/0.02
pdf=matplotlib.backends.backend_pdf.PdfPages('junk_qa.pdf')
vr=np.arange(-800,801,10)
def run(iv_,lab):
    o=slits[i:i+1].copy()[0]
    ff,r,_=c.chi2_best_template(o,w,f,iv_,lp,vr,pdf,plot=0,tflux=tf)
    print(f"{lab:38s}: T{r['chi2_teff']:.0f} log g {r['chi2_logg']:.1f} [Fe/H] {r['chi2_feh']:+.1f}  v_obs {r['chi2_v']:7.1f}  chi2 {r['chi2_tchi2']:.3f}")
    return ff,r
run(iv,'new solver, as is')
neg = f*np.sqrt(iv) < -5          # flux significantly below zero
iv1=iv.copy(); iv1[neg]=0
print('pixels with flux < -5 sigma:',neg.sum(), np.round(w[neg],1)[:20])
ff,r=run(iv1,'new solver, negative-flux pixels masked')
# 5-sigma clip against the best model, then refit
m=c.single_stellar_template(ff,w,f,iv1,lp,r['chi2_v'],5,tflux=tf)
clip=np.abs((f-m)*np.sqrt(iv1))>5; iv2=iv1.copy(); iv2[clip]=0
print('further pixels clipped at 5 sigma from best model:',clip.sum())
ff2,r2=run(iv2,'... plus 5-sigma clip, refit')
np.save('scl6_fix.npy',np.array([iv2]))
print('fixed template file:',ff2)
