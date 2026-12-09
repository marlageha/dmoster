# Ratio of measured to stated noise on the collate1d coadds: robust sd of (flux - running median)/sigma
import sys; sys.path.insert(0,'/Users/marla.geha/claude-projects/dmoster/velocity_review_figs')
from b16_spectra_lib import *
out=[]
for mk in ['dra2','UMa2-1','CVnII-1','del1A','scl6','7089l2','Pal13-8','6624e']:
    s,m=du.read_dmost(P+mk+'/dmost/dmost_'+mk+'.fits')
    for i in range(len(s)):
        try:
            obj=s[i]; h=fits.open(P+mk+'/collate1d_flex/'+obj['collate1d_filename'])
            w,f,iv,SN=du.load_coadd_collate1d(obj,h); L=du.vignetting_limits(obj,0,w); w,f,iv=[np.asarray(z,float)[L] for z in (w,f,iv)]
        except Exception: continue
        g=iv>0
        if g.sum()<500: continue
        r=(f-nd.median_filter(f,31,mode='nearest'))*np.sqrt(np.clip(iv,0,None)); r=r[g]
        ratio=1.4826*np.median(np.abs(r-np.median(r)))
        nneg=np.sum(f[g]*np.sqrt(iv[g])<-5); bad=du.bad_pixels(f,iv).sum()
        out.append((mk,i,str(obj['objname']),obj['collate1d_SN'],ratio,nneg/g.sum(),bad/g.sum(),obj['dmost_v_err']>0,obj['marz_flag']))
import pickle; pickle.dump(out,open('/private/tmp/claude-502/s/714113739337/scratchpad/vreview/noise_ratio.pkl','wb'))
a=np.array([(o[3],o[4],o[5],o[6],o[7]) for o in out],float)
print('slits',len(a))
for lo,hi in [(0,3),(3,5),(5,10),(10,25),(25,1e4)]:
    q=(a[:,0]>lo)&(a[:,0]<=hi); print(f'S/N {lo:g}-{hi:g}: N {q.sum():4d}  noise ratio median {np.median(a[q,1]):.2f}, 95th pct {np.percentile(a[q,1],95):.2f}, max {a[q,1].max():.1f};  masked frac median {np.median(a[q,3])*100:.2f}%  >5% masked: {np.sum(a[q,3]>0.05)}')
print('\nnoise ratio > 3:')
for o in sorted(out,key=lambda o:-o[4]):
    if o[4]>3: print(f'  {o[0]:8s} slit {o[1]:3d} {o[2]:14s} S/N {o[3]:6.1f} ratio {o[4]:5.1f} neg<-5sig {100*o[5]:5.1f}% masked {100*o[6]:5.1f}%  has velocity {o[7]}  marz {o[8]}')
