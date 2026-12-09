# Candidate bad_pixels: negative cut against the MEASURED noise (robust scatter about a running median).
import sys; sys.path.insert(0,'/Users/marla.geha/claude-projects/dmoster/velocity_review_figs')
from b16_spectra_lib import *
W=101
def meas_sigma(f):
    med=nd.median_filter(f,W,mode='nearest'); return med,1.4826*nd.median_filter(np.abs(f-med),W,mode='nearest')
def bad_new(f,iv,mode):
    sig=np.sqrt(np.clip(iv,0,None)); ref=nd.percentile_filter(f,90,W,mode='nearest')
    med,sm=meas_sigma(f)
    neg = (f < -5*sm) if mode=='zero' else ((f-med) < -5*sm)
    pos=((f-ref)*sig>10)&(f>1.2*np.abs(ref))
    return neg|pos, neg
CAT=[8498.02,8542.09,8662.14]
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
        v=obj['dmost_v'] if obj['dmost_v_err']>0 else 0
        cat=np.zeros(len(w),bool)
        for l in CAT: cat|=np.abs(w-l*(1+v/2.998e5))<3
        r={}
        r['old']=du.bad_pixels(f,iv)
        for mode in ['zero','median']: r[mode],_=bad_new(f,iv,mode)
        out.append(dict(mk=mk,i=i,name=str(obj['objname']),sn=obj['collate1d_SN'],vel=obj['dmost_v_err']>0,marz=obj['marz_flag'],
                        **{k:r[k][g].mean() for k in r},**{'cat_'+k:r[k][cat&g].sum() for k in r},ncat=(cat&g).sum()))
import pickle; pickle.dump(out,open('/private/tmp/claude-502/s/714113739337/scratchpad/vreview/badpix_new.pkl','wb'))
A=lambda k: np.array([o[k] for o in out],float)
sn=A('sn')
for k,lab in [('old','current (−5 stated σ below zero)'),('zero','new: −5 measured σ below zero'),('median','new: −5 measured σ below running median')]:
    fr=A(k); c=A('cat_'+k)
    print(f'{lab}: flagged (>5% masked) {np.sum(fr>0.05)} of {len(fr)};  median masked % by S/N <5/5-25/>25: '+' / '.join(f'{100*np.median(fr[(sn>a)&(sn<=b)]):.2f}' for a,b in [(0,5),(5,25),(25,1e9)])+f';  Ca triplet core pixels masked at S/N>25: {int(c[sn>25].sum())} of {int(A("ncat")[sn>25].sum())}')
print('\nflagged slits (>5% masked) under each rule:')
for o in sorted(out,key=lambda o:-o['zero']):
    if max(o['old'],o['zero'],o['median'])>0.05: print(f"  {o['mk']:8s} slit {o['i']:3d} {o['name']:14s} S/N {o['sn']:7.1f} vel {int(o['vel'])} marz {o['marz']}  masked %: current {100*o['old']:5.1f}  vs-zero {100*o['zero']:5.1f}  vs-median {100*o['median']:5.1f}")
