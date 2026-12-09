# Scan all masks: bad pixels in the template chi2 windows, and per-window velocity preference
# for the stored best template. Read-only. One pickle per mask in tscan/.
import sys, os, glob, pickle, traceback, numpy as np
os.environ.setdefault('DEIMOS_RAW','/Users/marla.geha/Dropbox/DEIMOS/')
sys.path.insert(0,'/Users/marla.geha/claude-projects/dmoster'); sys.path.insert(0,'/Users/marla.geha/claude-projects')
import warnings; warnings.filterwarnings('ignore')
from multiprocessing import Pool
OUT='/private/tmp/claude-502/s/714113739337/scratchpad/vreview/tscan/'
ROOT='/Users/marla.geha/data_pypeit_v1.9/'
WINS=[(6200,6750),(6950,7140),(7350,7550),(7800,8125),(8170,8210),(8350,8875)]
VR=np.arange(-800,801,10.)
def do_mask(mk):
    out=OUT+mk+'.pkl'
    if os.path.exists(out): return
    from astropy.io import fits
    from astropy.table import Table
    import scipy.ndimage as nd
    from dmost import dmost_utils as du
    from dmost.core import dmost_chi2_template as c
    rows=[]
    try:
        slits,mask=du.read_dmost(ROOT+mk+f'/dmost/dmost_{mk}.fits')
        tf_=glob.glob(ROOT+mk+'/dmost/telluric_'+mask['maskname'][0]+'_'+mask['fname'][0]+'*.fits')
        tel=Table.read(tf_[0]) if tf_ else None
        vh=float(np.mean(mask['vhelio']))
        for ii,o in enumerate(slits):
            if not (du.is_good_slit(o,remove_galaxies=1) and o['collate1d_SN']>1.5 and len(str(o['chi2_tfile']).strip())>0): continue
            r=dict(mask=mk,i=ii,objname=str(o['objname']).strip(),SN=float(o['collate1d_SN']),tfile=str(o['chi2_tfile']).strip(),
                   chi2_v=float(o['chi2_v']),tchi2=float(o['chi2_tchi2']),teff=float(o['chi2_teff']),logg=float(o['chi2_logg']),feh=float(o['chi2_feh']),
                   dmost_v=float(o['dmost_v']),dmost_v_err=float(o['dmost_v_err']),coadd_v=float(o['coadd_v']),coadd_good=float(o['coadd_good']),
                   emcee_v=np.array(o['emcee_v'],float),emcee_good=np.array(o['emcee_good'],float),emcee_v_err=np.array(o['emcee_v_err'],float),
                   vhelio=vh,serendip=int(o['serendip']),marz_flag=int(o['marz_flag']))
            try:
                h=fits.open(ROOT+mk+'/collate1d_flex/'+o['collate1d_filename'])
                w,f,iv,SN=du.load_coadd_collate1d(o,h); L=du.vignetting_limits(o,0,w); w,f,iv=w[L],f[L],iv[L]
                f,iv=du.correct_chip_gap(o['chip_gap_corr_collate1d'],np.median(o['chip_gap_b']),w,f,iv)
                lp=np.mean(o['fit_lsf_corr'][o['fit_lsf_corr']>0])/0.02
                tflux=np.interp(w,tel['wave'],nd.gaussian_filter1d(tel['flux'],lp,truncate=3)) if tel is not None else 1.0
                w,f,iv=[np.asarray(x,dtype=np.float64) for x in (w,f,iv)]
                cm,c2=c.create_chi2_masks(w)
                sig=f*np.sqrt(iv); good=iv>0
                neg=good&c2&(sig<-5)
                r['n_neg']=int(neg.sum()); r['min_sig']=float(sig[c2&good].min()) if (c2&good).any() else np.nan
                r['neg_wave']=w[neg][:10]
                # positive spikes vs running median (cosmics / sky residuals)
                med=nd.median_filter(f,15); dev=(f-med)*np.sqrt(iv)
                r['n_pos10']=int((good&c2&(dev>10)).sum()); r['n_negdev10']=int((good&c2&(dev<-10)).sum())
                r['n_zero_ivar_frac']=float(np.mean(~good[c2])) if c2.any() else np.nan
                # PER-WINDOW chi2(v) FOR THE STORED TEMPLATE, CONTINUUM FIXED AT stored chi2_v
                pw,pf,*_=du.read_template_linear(r['tfile'] if r['tfile'].startswith('/') else os.environ['DEIMOS_RAW']+'templates/pheonix/'+r['tfile'])
                mp=(pw>w.min()-30)&(pw<w.max()+30); pw,pf=pw[mp],nd.gaussian_filter1d(pf[mp],lp,truncate=3)
                npoly=7 if r['SN']>100 else 5
                def model(v): return np.interp(w,pw*np.exp(v/2.997924e5),pf)*tflux
                for tag,ivx in [('raw',iv),('negmask',np.where(sig<-5,0,iv))]:
                    p,_=c.fit_continuum(w,f,ivx,cm,model(r['chi2_v']),npoly); cont=c.faster_polyval(p,w)
                    R=np.array([((f-model(v)*cont)**2*ivx) for v in VR])   # (nv, npix)
                    W=np.array([c2&(w>a)&(w<b) for a,b in WINS])
                    cw=R@W.T.astype(float)                               # (nv, nwin) summed chi2
                    tot=cw.sum(1)
                    r[tag+'_vtot']=VR[tot.argmin()]
                    r[tag+'_vwin']=np.array([VR[cw[:,k].argmin()] if W[k].sum()>20 else np.nan for k in range(len(WINS))])
                    r[tag+'_npix']=W.sum(1)
                    r[tag+'_cw_at_tot']=cw[tot.argmin()]
                    # chi2 of each window at the CaT-preferred velocity (if CaT present)
                    if W[5].sum()>20:
                        kc=cw[:,5].argmin(); r[tag+'_vcat']=VR[kc]; r[tag+'_dchi2_cat']=cw[kc]-cw[tot.argmin()]
                    else:
                        r[tag+'_vcat']=np.nan; r[tag+'_dchi2_cat']=np.full(len(WINS),np.nan)
            except Exception as e:
                r['err']=repr(e)
            rows.append(r)
    except Exception as e:
        rows=[dict(mask=mk,fatal=traceback.format_exc())]
    pickle.dump(rows,open(out,'wb'))
if __name__=='__main__':
    masks=sorted(os.path.basename(os.path.dirname(os.path.dirname(p))) for p in glob.glob(ROOT+'*/dmost/dmost_*.fits') if '_ew_' not in p)
    masks=sorted(set(masks))
    if len(sys.argv)>1: masks=sys.argv[1:]
    with Pool(14) as P:
        for k,_ in enumerate(P.imap_unordered(do_mask,masks)):
            if k%25==0: print(k,len(masks),flush=True)
