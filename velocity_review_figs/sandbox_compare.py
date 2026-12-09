# Compare sandbox (velocity-review code) with production velocities, per mask.
import sys, json, os, numpy as np
sys.path.insert(0,'/Users/marla.geha/claude-projects/dmoster'); sys.path.insert(0,'/Users/marla.geha/claude-projects')
import warnings; warnings.filterwarnings('ignore')
from dmost import dmost_utils as du
SB='/Users/marla.geha/data_pypeit_sandbox_velreview/'; P='/Users/marla.geha/data_pypeit_v1.9/'
masks=sys.argv[1:] or ['del1A','scl6','7089l2','a17p90','Pal13-8']
allz=[]
for mk in masks:
    f=SB+mk+f'/dmost/dmost_{mk}.fits'
    if not os.path.exists(SB+mk+'/stage_times.json') or 'combine' not in json.load(open(SB+mk+'/stage_times.json')):
        print(f'{mk}: not finished'); continue
    n,mn=du.read_dmost(f); o,mo=du.read_dmost(P+mk+f'/dmost/dmost_{mk}.fits')
    assert np.all(n['objname']==o['objname'])
    star=(o['marz_flag']<2)
    vo,eo=o['dmost_v'],o['dmost_v_err']; vn,en=n['dmost_v'],n['dmost_v_err']
    ho=star&(eo>0); hn=star&(en>0); both=ho&hn
    dv=vn-vo; z=dv/np.sqrt(eo**2+en**2)
    ngood_o=np.sum(o['emcee_good']==1,axis=1); ngood_n=np.sum(n['emcee_good']==1,axis=1)
    T=json.load(open(SB+mk+'/stage_times.json'))
    print(f'\n=== {mk}: {star.sum()} stars, {mn["nexp"][0]} exposures')
    print(f'  velocities: production {ho.sum()}, new {hn.sum()} (gained {np.sum(hn&~ho)}, lost {np.sum(ho&~hn)})')
    print(f'  good exposure fits: production {int(np.sum(ngood_o[star]))}, new {int(np.sum(ngood_n[star]))};  coadd used: production {int(np.sum(both|ho)&0) or int(np.sum(ho&(o["coadd_flag"]==1)))}, new {int(np.sum(hn&(n["coadd_flag"]==1)))}')
    if both.sum():
        print(f'  dv = new - prod (km/s): median {np.median(dv[both]):+.2f}, robust sigma {1.4826*np.median(np.abs(dv[both]-np.median(dv[both]))):.2f}; |dv|/err: median {np.median(np.abs(z[both])):.2f}, >3: {np.sum(np.abs(z[both])>3)}, |dv|>20 km/s: {np.sum(np.abs(dv[both])>20)}')
        print(f'  errors: median prod {np.median(eo[both]):.2f}, new {np.median(en[both]):.2f}')
        big=np.where(both&(np.abs(dv)>20))[0]
        for i in big[:8]: print(f'     {str(o["objname"][i])[:14]:14s} S/N {o["collate1d_SN"][i]:6.1f}: prod {vo[i]:8.1f}±{eo[i]:.1f} -> new {vn[i]:8.1f}±{en[i]:.1f}  (template v {o["chi2_v"][i]:.0f} -> {n["chi2_v"][i]:.0f})')
        allz.append(z[both])
    lost=np.where(ho&~hn)[0]
    for i in lost[:5]: print(f'     LOST {str(o["objname"][i])[:14]:14s} S/N {o["collate1d_SN"][i]:.1f} prod {vo[i]:.1f}±{eo[i]:.1f} ngood new {ngood_n[i]} coadd_good {n["coadd_good"][i]}')
    print('  stage times (s):',{k:round(v) for k,v in T.items() if k!='ncpu'},' ncpu',T.get('ncpu'))
    nfit_e=int(np.sum(n['emcee_f_acc']>0)); nfit_c=int(np.sum(n['coadd_f_acc']>0)); nfit_co=int(np.sum(o['coadd_f_acc']>0))
    print(f'  fits: exposure {nfit_e}, coadd {nfit_c} (production coadd fits {nfit_co});  steps median {np.median(n["emcee_nsamp"][n["emcee_f_acc"]>0]):.0f}')
