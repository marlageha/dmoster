# Max-likelihood (v,w) for high-S/N exposures under new code with single changes reverted to production behaviour.
import sys, os, numpy as np, warnings, pickle; warnings.filterwarnings('ignore')
os.environ.setdefault('DEIMOS_RAW','/Users/marla.geha/Dropbox/DEIMOS/')
sys.path.insert(0,'/Users/marla.geha/claude-projects/dmoster')
import scipy.ndimage as nd
from scipy.optimize import minimize
from astropy.io import fits
from astropy.table import Table
import glob
from dmost import dmost_utils as du
from dmost.core import dmost_emcee as E
from multiprocessing import Pool
SB='/Users/marla.geha/data_pypeit_sandbox_velreview/'; P='/Users/marla.geha/data_pypeit_v1.9/'; C=2.997924e5
def old_template(tfile):
    d=fits.open(os.environ['DEIMOS_RAW']+'/templates/pheonix/'+tfile)[1].data
    return np.exp(np.array(d['wave']).flatten()), np.array(d['flux']).flatten()
def build(wave,tell,tfile,lsf,cfg):
    dmin,dmax=wave.min()-20,wave.max()+20
    pw,pf=(old_template(tfile) if cfg['tmpl']=='old' else E.read_best_template(tfile))
    mp=(pw>dmin-15)&(pw<dmax+15); mt=(tell['wave']>dmin)&(tell['wave']<dmax)
    lp=lsf/0.02
    sp=nd.gaussian_filter1d(pf[mp],lp,truncate=3); pw=pw[mp]
    st=nd.gaussian_filter1d(tell['flux'][mt],lp,truncate=3); tw=np.asarray(tell['wave'][mt],float)
    if cfg['resample']: pw,sp=du.resample_model(pw,sp); tw,st=du.resample_model(tw,st)
    return np.asarray(pw,float),np.asarray(sp,float),tw,np.asarray(st,float)
def polyfit(theta,wave,flux,ivar,tw,st,pw,sp,npoly,wt):
    lam=wave-theta[1]*0.02; m_=np.interp(lam,tw,st)*np.interp(lam*np.exp(-theta[0]/C),pw,sp)
    m=(flux>np.percentile(flux,5))&(flux<np.percentile(flux,99.9))
    return np.polyfit(wave[m],flux[m]/m_[m],npoly,w=(ivar[m] if wt=='ivar' else np.sqrt(ivar[m])))
def chi2(theta,wave,flux,ivar,tw,st,pw,sp,pfit):
    return np.sum((flux-E.mk_single_model(theta,wave,flux,ivar,tw,st,sp,pw,0,pfit))**2*ivar)
def fit(theta0,*a):
    r=minimize(lambda t: chi2(t,*a),theta0,method='Nelder-Mead',options=dict(xatol=0.002,fatol=0.01,maxiter=600)); return r.x
CFG={'new':dict(tmpl='new',resample=True,badpix=True,wt='sqrt',cont='refit'),
     'old template':dict(tmpl='old',resample=True,badpix=True,wt='sqrt',cont='refit'),
     'no resample':dict(tmpl='new',resample=False,badpix=True,wt='sqrt',cont='refit'),
     'no bad-pixel mask':dict(tmpl='new',resample=True,badpix=False,wt='sqrt',cont='refit'),
     'ivar weights':dict(tmpl='new',resample=True,badpix=True,wt='ivar',cont='refit'),
     'continuum fixed at guess-vhelio':dict(tmpl='new',resample=True,badpix=True,wt='sqrt',cont='fixed_off'),
     'all production':dict(tmpl='old',resample=False,badpix=False,wt='ivar',cont='fixed_off')}
def one(job):
    mk,arg,e=job
    n,mn=du.read_dmost(SB+mk+f'/dmost/dmost_{mk}.fits'); o,_=du.read_dmost(P+mk+f'/dmost/dmost_{mk}.fits'); s=n[arg]
    h=fits.open(P+mk+'/Science/'+mn['spec1d_filename'][e])
    w,f,iv,sky=du.load_spectrum(s,e,h); L=du.vignetting_limits(s,e,w); w,f,iv=w[L],f[L],iv[L]
    f,iv=du.correct_chip_gap(s['chip_gap_corr'][e],s['chip_gap_b'][e],w,f,iv); w,f,iv=[np.asarray(z,float) for z in (w,f,iv)]
    tf=glob.glob(SB+mk+'/dmost/telluric_'+mk+'_'+mn['fname'][e]+'*.fits'); tell=Table.read(tf[0])
    npoly=7 if s['SN'][e]>100 else 5
    vh=mn['vhelio'][e]; th_new=np.array([n['emcee_v'][arg,e]-vh+du.VELOCITY_ZP, n['emcee_w'][arg,e]])
    out={}
    for name,cfg in CFG.items():
        ivx=du.mask_bad_pixels(f,iv) if cfg['badpix'] else iv
        pw,sp,tw,st=build(w,tell,str(s['chi2_tfile']).strip(),s['fit_lsf_corr'][e],cfg)
        if cfg['cont']=='refit':
            pf=polyfit(th_new,w,f,ivx,tw,st,pw,sp,npoly,cfg['wt'])
            th=fit(th_new,w,f,ivx,tw,st,pw,sp,pf); pf=polyfit(th,w,f,ivx,tw,st,pw,sp,npoly,cfg['wt']); th=fit(th,w,f,ivx,tw,st,pw,sp,pf)
        else:
            wg=s['telluric_w'][e] if abs(s['telluric_w'][e])<=40 else 0
            pf=polyfit([s['chi2_v']-vh,wg],w,f,ivx,tw,st,pw,sp,npoly,cfg['wt'])
            th=fit(th_new,w,f,ivx,tw,st,pw,sp,pf)
        out[name]=th[0]+vh-du.VELOCITY_ZP
    out['emcee_new']=n['emcee_v'][arg,e]; out['emcee_prod']=o['emcee_v'][arg,e]
    return (mk,arg,e,out)
if __name__=='__main__':
    jobs=[]
    for mk,exps in [('UMa2-1',None),('del1A',[3,0]),('CVnII-1',[4,0])]:
        n,_=du.read_dmost(SB+mk+f'/dmost/dmost_{mk}.fits'); o,_=du.read_dmost(P+mk+f'/dmost/dmost_{mk}.fits')
        same=np.array([str(a).strip()==str(b).strip() for a,b in zip(o['chi2_tfile'],n['chi2_tfile'])])
        for e in (exps if exps else range(n['emcee_v'].shape[1])):
            for arg in np.where(same&(n['collate1d_SN']>25)&(n['emcee_good'][:,e]==1)&(o['emcee_good'][:,e]==1))[0][:12]: jobs.append((mk,int(arg),e))
    print(len(jobs),'exposure fits',flush=True)
    with Pool(4) as p: res=p.map(one,jobs)
    pickle.dump(res,open('zp_ablation.pkl','wb'))
    for mk,e in sorted({(r[0],r[2]) for r in res}):
        R=[r[3] for r in res if r[0]==mk and r[2]==e]
        line=f'{mk:8s} exp{e} (N {len(R):2d}) emcee new-prod {np.median([x["emcee_new"]-x["emcee_prod"] for x in R]):+.3f} | ML: '
        line+='  '.join(f'{k}: {np.median([x[k]-x["new"] for x in R]):+.3f}' for k in CFG if k!='new')
        print(line)
