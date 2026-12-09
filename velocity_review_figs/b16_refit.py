'''
B16 test: refit template selection for star-mask measurements whose template Teff
disagrees with color (and a control sample), keeping chi2 and v for every template,
so "unrestricted" and "color-restricted" choices come from the same pass.
'''
import sys, os, glob, re, time, pickle, numpy as np, warnings; warnings.filterwarnings('ignore')
os.environ.setdefault('DEIMOS_RAW','/Users/marla.geha/Dropbox/DEIMOS/')
sys.path.insert(0,'/Users/marla.geha/claude-projects/dmoster'); sys.path.insert(0,'/Users/marla.geha/claude-projects')
from multiprocessing import get_context
OUT='/private/tmp/claude-502/s/714113739337/scratchpad/vreview/b16/'
P='/Users/marla.geha/data_pypeit_v1.9/'

def build_sample(seed=1):
    from astropy.table import Table
    D='/Users/marla.geha/data_pypeit_v1.9_flatprior_stage2/dmost_alldata/'
    c=np.load('b16_coef.npy'); latest={}
    for f in glob.glob(D+'full_dmost_alldata_*.fits'):
        m=re.match(r".*full_dmost_alldata_(\d{8})_(.*)\.fits",f)
        if m is None: continue
        d,sy=m.groups()
        if sy not in latest or d>latest[sy][0]: latest[sy]=(d,f)
    rows=[]
    for sy,(d,f) in sorted(latest.items()):
        t=Table.read(f)
        for i in range(len(t)):
            g,r=float(t['gmag_o'][i]),float(t['rmag_o'][i])
            if t['serendip'][i]==1 or not (g>0 and r>0 and np.hypot(t['gmag_err'][i],t['rmag_err'][i])<0.1): continue
            names=str(t['masknames'][i]).split('+')
            MV,ME,MT,MS,MZ=[np.atleast_1d(np.asarray(t[k][i],float)) for k in ['mask_v','mask_v_err','mask_teff','mask_SN','mask_marz_flag']]
            good=(ME>0)&(MT>0)&(MZ<2)&np.isfinite(MV)
            if good.sum()<2: continue
            for j in np.where(good)[0]:
                if j>=len(names): continue
                oth=good.copy(); oth[j]=False; w=1/ME[oth]**2
                rows.append(dict(sys=sy,obj=str(t['objname'][i]),ra=float(t['RA'][i]),dec=float(t['DEC'][i]),mask=names[j],gr=g-r,
                                 tc=float(np.polyval(c,np.clip(g-r,-0.3,1.8))),teff_prod=MT[j],sn=MS[j],v_prod=MV[j],ve_prod=ME[j],
                                 vo=float(np.sum(w*MV[oth])/w.sum()),eo=float(1/np.sqrt(w.sum())),pmem=float(t['Pmem'][i])))
    out=[r for r in rows if abs(r['teff_prod']-r['tc'])>900]; con=[r for r in rows if abs(r['teff_prod']-r['tc'])<=900]
    rng=np.random.default_rng(seed); con=[con[k] for k in rng.choice(len(con),300,replace=False)]
    for r in out: r['group']='outlier'
    for r in con: r['group']='control'
    return out+con

_DM={}
def job(r):
    from astropy.io import fits
    from astropy.table import Table
    import scipy.ndimage as nd
    from dmost import dmost_utils as du
    from dmost.core import dmost_chi2_template as ct
    t0=time.time(); mk=r['mask']
    try:
        if mk not in _DM:
            _DM.clear(); _DM[mk]=du.read_dmost(P+mk+'/dmost/dmost_'+mk+'.fits')
        s,m=_DM[mk]
        d=np.hypot((s['RA']-r['ra'])*np.cos(np.radians(r['dec'])),s['DEC']-r['dec'])*3600; ii=int(np.argmin(d))
        if d[ii]>1.0: return dict(r,err='no slit match (%.1f")'%d[ii])
        obj=s[ii]
        if not (du.is_good_slit(obj,remove_galaxies=1) and obj['collate1d_SN']>1.5): return dict(r,err='not a good slit')
        h=fits.open(P+mk+'/collate1d_flex/'+obj['collate1d_filename'])
        w,f,iv,SN=du.load_coadd_collate1d(obj,h); L=du.vignetting_limits(obj,0,w); w,f,iv=w[L],f[L],iv[L]
        f,iv=du.correct_chip_gap(obj['chip_gap_corr_collate1d'],np.median(obj['chip_gap_b']),w,f,iv)
        iv=du.mask_bad_pixels(f,iv)
        lp=np.mean(obj['fit_lsf_corr'][obj['fit_lsf_corr']>0])/0.02
        tf=glob.glob(P+mk+'/dmost/telluric_'+m['maskname'][0]+'_'+m['fname'][0]+'*.fits'); tflux=1.0
        if tf:
            tel=Table.read(tf[0]); tflux=np.interp(w,tel['wave'],nd.gaussian_filter1d(tel['flux'],lp,truncate=3))
        files,grid=ct.get_stellar_template_files(obj['collate1d_SN'])
        cm,c2=ct.create_chi2_masks(w); npoly=7 if obj['collate1d_SN']>100 else 5
        dmin,dmax=np.min(w)-20,np.max(w)+20; vr=np.arange(-800,801,10)
        T=[]
        for pf in sorted(files):
            pw,pfl,teff,logg,feh=du.read_template_linear(pf); mp=(pw>dmin)&(pw<dmax)
            v,chi=ct.chi2_single_stellar_template(pfl[mp],pw[mp],w,f,iv,lp,vr,cm,c2,npoly,tflux=tflux)
            T.append((pf.split('pheonix/')[1],teff,logg,feh,v,chi))
        T=np.array(T,dtype=[('file','U60'),('teff','f8'),('logg','f8'),('feh','f8'),('v','f8'),('chi2','f8')])
        return dict(r,err='',slit=ii,sn_coadd=float(obj['collate1d_SN']),grid=grid,vcorr=float(np.mean(m['vhelio'])-du.VELOCITY_ZP),
                    chi2_tfile_prod=str(obj['chi2_tfile']),T=T,secs=time.time()-t0)
    except Exception as e:
        return dict(r,err=type(e).__name__+': '+str(e)[:100])

if __name__=='__main__':
    S=build_sample(); print(len(S),'measurements:',sum(r['group']=='outlier' for r in S),'outliers,',sum(r['group']=='control' for r in S),'controls',flush=True)
    # GROUP BY GRID (ONE GRID CACHED PER WORKER) AND BY MASK (dmost FILE READ ONCE)
    def grid_of(sn): return 'grid1' if sn>=25 else ('grid2' if sn>10 else 'grid3')
    res=[]; t0=time.time()
    for g in ['grid3','grid2','grid1']:
        J=sorted([r for r in S if grid_of(r['sn'])==g],key=lambda r:r['mask'])
        if not J: continue
        with get_context('spawn').Pool(8) as pool:
            for k,x in enumerate(pool.imap_unordered(job,J,chunksize=4)):
                res.append(x)
                if (len(res)%100)==0: print(f'{len(res)}/{len(S)} done, {time.time()-t0:.0f} s',flush=True)
        pickle.dump(res,open(OUT+'b16_results.pkl','wb'))
    pickle.dump(res,open(OUT+'b16_results.pkl','wb'))
    print('finished',len(res),'errors',sum(1 for x in res if x['err']),f'{time.time()-t0:.0f} s',flush=True)
