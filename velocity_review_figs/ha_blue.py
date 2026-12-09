import sys, pickle, numpy as np, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0,'/Users/marla.geha/claude-projects/dmoster')
from dmost import dmost_utils as du
from collections import defaultdict
R=[r for r in pickle.load(open('vig_rows_all.pkl','rb')) if 2300<r['wmax']-r['wmin']<2900 and r['wmax']<=9600 and r['wmin']<6620]
bym=defaultdict(list)
for r in R: bym[r['mask']].append(r)
out=[]
for mk,rows in bym.items():
    try:
        s,m=du.read_dmost(f'/Users/marla.geha/data_pypeit_v1.9/{mk}/dmost/dmost_{mk}.fits')
    except Exception: continue
    for r in rows:
        e=r['exp']; v=s['emcee_v'][r['slit'],e]
        v=v-m['vhelio'][e] if np.isfinite(v) and abs(v)<1500 and v!=-1 else (s['dmost_v'][r['slit']]-m['vhelio'][e] if abs(s['dmost_v'][r['slit']])<1500 else np.nan)
        r['ha']=6562.8*(1+v/2.998e5) if np.isfinite(v) else 6562.8
        out.append(r)
pickle.dump(out,open('ha_rows.pkl','wb')); print(len(out))
