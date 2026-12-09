import glob, pickle, numpy as np
R=[]; fatal=[]
for p in glob.glob('tscan/*.pkl'):
    for r in pickle.load(open(p,'rb')):
        if 'fatal' in r: fatal.append(r['mask'])
        elif 'err' not in r and 'raw_vtot' in r: R.append(r)
print(f'masks {len(glob.glob("tscan/*.pkl"))}, fatal {len(fatal)}, slits analysed {len(R)}')
A=lambda k: np.array([r[k] for r in R],float)
SN=A('SN'); vt=A('raw_vtot'); vn=A('negmask_vtot'); vc=A('raw_vcat'); nneg=A('n_neg'); vs=A('chi2_v')
dv=A('dmost_v'); vh=A('vhelio'); vfin=dv-vh+0.1   # final velocity in observed frame
WN=['Ha 6200-6750','6950-7140','7350-7550','7800-8125','Na 8170-8210','CaT 8350-8875']
print('\n--- 1. negative-flux pixels (< -5 sigma) in chi2 windows of the coadd')
print(f'slits with >=1: {np.sum(nneg>0)} ({100*np.mean(nneg>0):.1f}%), >=5: {np.sum(nneg>=5)}')
ch=np.abs(vn-vt)>20
print(f'template velocity (stored template) moves >20 km/s when they are masked: {ch.sum()}')
print('   of which final dmost_v was at the bad (raw) velocity (|vfin-vt|<20):',np.sum(ch&(np.abs(vfin-vt)<20)&(dv>-900)))
print('\n--- 2. solutions where the CaT window disagrees with the total (>30 km/s), CaT window has a real minimum')
cat=np.array([r['raw_npix'][5] for r in R])>200
dc=np.array([r['raw_dchi2_cat'] for r in R])  # per-window chi2 change moving from vtot to vcat
gain_cat=-dc[:,5]                              # how much CaT prefers its own v
dis=cat&(np.abs(vc-vt)>30)&(gain_cat>25)       # CaT prefers its own v by >5 sigma
print(f'slits {dis.sum()} ({100*dis.sum()/cat.sum():.1f}% of slits with CaT coverage)')
drv=np.argmax(dc,axis=1)   # window that most opposes moving to the CaT velocity
for k in range(6): print(f'   window driving the total away from CaT: {WN[k]:15s} {np.sum(dis&(drv==k))}')
fin_at_t=dis&(np.abs(vfin-vt)<20)&(dv>-900); fin_at_c=dis&(np.abs(vfin-vc)<20)&(dv>-900)
print(f'   final dmost_v at the total velocity: {fin_at_t.sum()}, at the CaT velocity: {fin_at_c.sum()}, elsewhere/none: {dis.sum()-fin_at_t.sum()-fin_at_c.sum()}')
print('   S/N of these: median %.1f; with S/N>10: %d'%(np.median(SN[dis]),np.sum(dis&(SN>10))))
print('\n--- 3. total minimum at the grid edge (|v|=800):',np.sum(np.abs(vt)>=800), ' stored chi2_v at old edge (-500/490):',np.sum((vs<=-500)|(vs>=490)))
print('\n--- 4. other pixel outliers: slits with >=1 pixel >10 sigma above / below a 15-pixel running median:',np.sum(A('n_pos10')>0),np.sum(A('n_negdev10')>0))
pickle.dump(dict(R=R,dis=dis,ch=ch,drv=drv),open('tscan_eval.pkl','wb'))
