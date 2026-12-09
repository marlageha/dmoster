import pickle, numpy as np
R=pickle.load(open('s3_rows.pkl','rb')); F=pickle.load(open('s3_ref.pkl','rb')); vref,eref=F['vref'],F['eref']
A=lambda k: np.array([r[k] for r in R],float)
vE,eE,vC,eC,cg,ng,nx,nrun=A('vE'),A('eE'),A('vC'),A('eC'),A('cgood'),A('ngood'),A('nexp'),A('nrun')
FL=1.5   # km/s added in quadrature for mask-to-mask zero-point scatter
has=np.isfinite(vref)
def stats(v,e,sel):
    z=(v[sel]-vref[sel])/np.sqrt(e[sel]**2+eref[sel]**2+FL**2)
    if sel.sum()<10: return '      n<10            '
    out=np.mean(np.abs(z)>5); rs=1.4826*np.median(np.abs(z-np.median(z)))
    return f'{sel.sum():5d} out {100*out:5.1f}% sig {rs:4.2f}'
print('Both available (ngood>=1 and coadd_good), against the repeat reference; z = dv / sqrt(e^2+e_ref^2+1.5^2)')
print('   "out" = |z|>5 (catastrophic); "sig" = robust width of z (1 = errors correct)')
bins=[0,1,2,3,5,7,10,15,25,1e9]
both=has&(ng>=1)&(cg==1)
print(f'{"eE_rand bin":14s} | {"exposures":27s} | {"coadd":27s} | median eC/eE')
for a,b in zip(bins[:-1],bins[1:]):
    s=both&(eE>=a)&(eE<b)
    print(f'{a:4g}-{b:<6g} km/s | {stats(vE,eE,s):27s} | {stats(vC,eC,s):27s} | {np.median(eC[s]/eE[s]) if s.sum() else np.nan:.2f}')
print('\nBy number of good exposures (both available):')
for k in [1,2,3,4,5]:
    s=both&(ng==k) if k<5 else both&(ng>=5)
    print(f'ngood {k}{"+" if k==5 else " "}          | {stats(vE,eE,s):27s} | {stats(vC,eC,s):27s} | eE median {np.median(eE[s]):.1f}')
print('\nngood = 1, by eE_rand:')
for a,b in zip(bins[:-1],bins[1:]):
    s=both&(ng==1)&(eE>=a)&(eE<b); print(f'{a:4g}-{b:<6g} km/s | {stats(vE,eE,s):27s} | {stats(vC,eC,s):27s}')
print('\nngood >= 2, by eE_rand:')
for a,b in zip(bins[:-1],bins[1:]):
    s=both&(ng>=2)&(eE>=a)&(eE<b); print(f'{a:4g}-{b:<6g} km/s | {stats(vE,eE,s):27s} | {stats(vC,eC,s):27s}')
print('\nBy good fraction ngood/nrun (both available, nrun>=2):')
for a,b in [(0,0.34),(0.34,0.51),(0.51,0.76),(0.76,1.01)]:
    fr=ng/np.maximum(nrun,1); s=both&(nrun>=2)&(fr>a)&(fr<=b); print(f'frac {a:.2f}-{b:.2f}      | {stats(vE,eE,s):27s} | {stats(vC,eC,s):27s}')
print('\nCoadd only (ngood = 0, coadd good):', stats(vC,eC,has&(ng==0)&(cg==1)))
