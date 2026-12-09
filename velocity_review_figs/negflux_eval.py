import glob, re, pickle, numpy as np, warnings; warnings.filterwarnings('ignore')
from astropy.table import Table
from astropy.coordinates import SkyCoord; import astropy.units as u
from collections import Counter
R=pickle.load(open('negflux_rows.pkl','rb'))
med=np.array([r['med'] for r in R]); sn=np.array([r['sn'] for r in R]); v=np.array([r['v'] for r in R]); ve=np.array([r['verr'] for r in R])
ok=np.isfinite(med); neg=ok&(med<=0); hasv=(v>-998)&(ve>0)
print(f'slits reaching the template stage (S/N > 1.5, good, non-galaxy): {ok.sum()}')
print(f'  median flux <= 0: {neg.sum()} ({100*neg.mean():.1f}%)  in {len({R[i]["mask"] for i in np.where(neg)[0]})} masks; serendips among them: {sum(R[i]["serendip"]==1 for i in np.where(neg)[0])}')
for a,b in [(1.5,3),(3,5),(5,10),(10,1e9)]:
    q=ok&(sn>a)&(sn<=b); print(f'    S/N {a:g}-{b:g}: {np.sum(q&neg)} of {q.sum()} negative')
print(f'  negative with a production velocity: {np.sum(neg&hasv)}  (positive with velocity: {np.sum(~neg&ok&hasv)})')
print('  top masks:',Counter(R[i]['mask'] for i in np.where(neg)[0]).most_common(8))
# compare negative-flux velocities to the same star on other masks (stage-2 combined catalogs)
D='/Users/marla.geha/data_pypeit_v1.9_flatprior_stage2/dmost_alldata/'
latest={}
for f in glob.glob(D+'full_dmost_alldata_*.fits'):
    m=re.match(r'.*full_dmost_alldata_(\d{8}[a-z]?)_(.+)\.fits$',f)
    if m and (m.group(2) not in latest or m.group(1)>latest[m.group(2)][0]): latest[m.group(2)]=(m.group(1),f)
cats=[Table.read(f) for d,f in latest.values()]
cra=np.concatenate([np.asarray(t['RA'],float) for t in cats]); cdec=np.concatenate([np.asarray(t['DEC'],float) for t in cats])
ref=[(t,k) for t in cats for k in range(len(t))]; cc=SkyCoord(cra*u.deg,cdec*u.deg)
idx=np.where(neg&hasv)[0]; rows=[]
if len(idx):
    sc=SkyCoord([R[i]['ra'] for i in idx]*u.deg,[R[i]['dec'] for i in idx]*u.deg); j,sep,_=sc.match_to_catalog_sky(cc)
    for i,jj,ss in zip(idx,j,sep.arcsec):
        r=R[i]; vo=eo=np.nan; nother=0
        if ss<1.25:
            t,k=ref[jj]; names=str(t['masknames'][k]).split('+'); MV=np.atleast_1d(np.asarray(t['mask_v'][k],float)); ME=np.atleast_1d(np.asarray(t['mask_v_err'][k],float))
            oth=[(MV[n],ME[n]) for n,nm in enumerate(names) if n<len(MV) and nm.strip()!=r['mask'] and ME[n]>0 and np.isfinite(MV[n])]
            if oth:
                a=np.array(oth); w=1/a[:,1]**2; vo=np.sum(w*a[:,0])/w.sum(); eo=1/np.sqrt(w.sum()); nother=len(oth)
        rows.append((r['mask'],r['obj'],r['sn'],r['med'],r['v'],r['verr'],r['nexp'],r['coadd_flag'],r['teff'],vo,eo,nother))
    print(f'\n negative-flux slits with a production velocity: {len(rows)}; with another mask of the same star: {sum(np.isfinite(x[9]) for x in rows)}')
    print('  mask      objname            S/N   medflux    v      verr  nexp coadd  Teff |  v_other  err  n   dv/sigma')
    for x in sorted(rows,key=lambda x:-x[2]):
        dv=(x[4]-x[9])/np.hypot(x[5],x[10]) if np.isfinite(x[9]) else np.nan
        print(f'  {x[0]:9s} {x[1]:16s} {x[2]:5.1f} {x[3]:8.1f} {x[4]:7.1f} {x[5]:6.1f} {x[6]:3d} {x[7]:4d} {x[8]:6.0f} | {x[9]:7.1f} {x[10]:5.1f} {x[11]:2d}  {dv:6.1f}')
pickle.dump(rows,open('negflux_eval.pkl','wb'))
