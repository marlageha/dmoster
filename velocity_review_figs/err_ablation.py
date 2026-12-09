import sys, numpy as np, pickle, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0,'.')
from zp_ablation import *
def sigma_v(th,*a):
    # 1-sigma from chi2 curvature in v (w profiled by a short re-fit at each v)
    dv=0.5 if True else 0.5
    c=[]
    for v in (th[0]-dv,th[0],th[0]+dv):
        r=minimize(lambda w: chi2([v,w[0]],*a),[th[1]],method='Nelder-Mead',options=dict(xatol=0.002,fatol=0.005)); c.append(r.fun)
    curv=(c[0]-2*c[1]+c[2])/dv**2
    return np.sqrt(2/curv) if curv>0 else np.nan
CF={k:CFG[k] for k in ['new','old template','no bad-pixel mask','continuum fixed at guess-vhelio','all production']}
def one_err(job):
    mk,arg,e=job
    n,mn=du.read_dmost(SB+mk+f'/dmost/dmost_{mk}.fits'); o,_=du.read_dmost(P+mk+f'/dmost/dmost_{mk}.fits'); s=n[arg]
    h=fits.open(P+mk+'/Science/'+mn['spec1d_filename'][e])
    w,f,iv,sky=du.load_spectrum(s,e,h); L=du.vignetting_limits(s,e,w); w,f,iv=w[L],f[L],iv[L]
    f,iv=du.correct_chip_gap(s['chip_gap_corr'][e],s['chip_gap_b'][e],w,f,iv); w,f,iv=[np.asarray(z,float) for z in (w,f,iv)]
    tell=Table.read(glob.glob(SB+mk+'/dmost/telluric_'+mk+'_'+mn['fname'][e]+'*.fits')[0]); npoly=7 if s['SN'][e]>100 else 5
    vh=mn['vhelio'][e]; th0=np.array([n['emcee_v'][arg,e]-vh+du.VELOCITY_ZP,n['emcee_w'][arg,e]]); out={}
    for name,cfg in CF.items():
        ivx=du.mask_bad_pixels(f,iv) if cfg['badpix'] else iv
        pw,sp,tw,st=build(w,tell,str(s['chi2_tfile']).strip(),s['fit_lsf_corr'][e],cfg)
        if cfg['cont']=='refit':
            pf=polyfit(th0,w,f,ivx,tw,st,pw,sp,npoly,cfg['wt']); th=fit(th0,w,f,ivx,tw,st,pw,sp,pf); pf=polyfit(th,w,f,ivx,tw,st,pw,sp,npoly,cfg['wt']); th=fit(th,w,f,ivx,tw,st,pw,sp,pf)
        else:
            wg=s['telluric_w'][e] if abs(s['telluric_w'][e])<=40 else 0
            pf=polyfit([s['chi2_v']-vh,wg],w,f,ivx,tw,st,pw,sp,npoly,cfg['wt']); th=fit(th0,w,f,ivx,tw,st,pw,sp,pf)
        out[name]=sigma_v(th,w,f,ivx,tw,st,pw,sp,pf)
    out['emcee_new']=(n['emcee_v_err84'][arg,e]-n['emcee_v_err16'][arg,e])/2; out['emcee_prod']=(o['emcee_v_err84'][arg,e]-o['emcee_v_err16'][arg,e])/2
    out['sn']=s['SN'][e]
    return out
if __name__=='__main__':
    jobs=[]
    for mk in ['UMa2-1','CVnII-1','dra2']:
        n,_=du.read_dmost(SB+mk+f'/dmost/dmost_{mk}.fits'); o,_=du.read_dmost(P+mk+f'/dmost/dmost_{mk}.fits')
        same=np.array([str(a).strip()==str(b).strip() for a,b in zip(o['chi2_tfile'],n['chi2_tfile'])])
        for arg in np.where(same&(n['emcee_good'][:,0]==1)&(o['emcee_good'][:,0]==1)&(n['marz_flag']<2))[0]: jobs.append((mk,int(arg),0))
    print(len(jobs),'exposure fits',flush=True)
    with Pool(4) as p: res=p.map(one_err,jobs)
    pickle.dump(res,open('err_ablation.pkl','wb'))
    sn=np.array([r['sn'] for r in res])
    for lo,hi in [(0,10),(10,25),(25,1e4)]:
        q=(sn>lo)&(sn<=hi); R=[r for r,k in zip(res,q) if k]
        print(f'S/N {lo:g}-{hi:g} (N {q.sum()}): emcee new/prod {np.nanmedian([r["emcee_new"]/r["emcee_prod"] for r in R]):.3f} | curvature error relative to new: '+'  '.join(f'{k} {np.nanmedian([r[k]/r["new"] for r in R]):.3f}' for k in CF if k!='new')+f' | curvature new vs emcee new {np.nanmedian([r["new"]/r["emcee_new"] for r in R]):.3f}')
