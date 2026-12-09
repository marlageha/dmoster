import sys, os, glob, pickle, numpy as np, warnings; warnings.filterwarnings('ignore')
os.environ.setdefault('DEIMOS_RAW','/Users/marla.geha/Dropbox/DEIMOS/')
sys.path.insert(0,'/Users/marla.geha/claude-projects/dmoster'); sys.path.insert(0,'/Users/marla.geha/claude-projects')
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from astropy.io import fits
from astropy.table import Table
import scipy.ndimage as nd
from dmost import dmost_utils as du
from dmost.core import dmost_chi2_template as ct
OUT='/private/tmp/claude-502/s/714113739337/scratchpad/vreview/b16/'; FIG='/Users/marla.geha/claude-projects/dmoster/velocity_review_figs/'; P='/Users/marla.geha/data_pypeit_v1.9/'
res=pickle.load(open(OUT+'b16_eval.pkl','rb'))
ch=[x for x in res if x['a']!=x['b']]
gain=lambda x: abs(x['dvb'])-abs(x['dva'])
improved=sorted([x for x in ch if gain(x)>20],key=lambda x:-x['sn'])
worse=sorted([x for x in ch if gain(x)<-20],key=lambda x:-x['sn'])
same=sorted([x for x in ch if abs(gain(x))<=20],key=lambda x:-x['sn'])
# a spread in S/N: highest, middle, lowest of the improved; best-S/N worsened; one changed-but-same
pick=[]
if improved: pick+= [improved[0],improved[len(improved)//2],improved[-1]]
pick+= worse[:2]; pick+= same[:1]
pick=list({id(x):x for x in pick}.values())
def load(x):
    s,m=du.read_dmost(P+x['mask']+'/dmost/dmost_'+x['mask']+'.fits'); obj=s[x['slit']]
    h=fits.open(P+x['mask']+'/collate1d_flex/'+obj['collate1d_filename'])
    w,f,iv,SN=du.load_coadd_collate1d(obj,h); L=du.vignetting_limits(obj,0,w); w,f,iv=w[L],f[L],iv[L]
    f,iv=du.correct_chip_gap(obj['chip_gap_corr_collate1d'],np.median(obj['chip_gap_b']),w,f,iv)
    w,f,iv=[np.asarray(z,float) for z in (w,f,iv)]; iv=du.mask_bad_pixels(f,iv)
    lp=np.mean(obj['fit_lsf_corr'][obj['fit_lsf_corr']>0])/0.02
    tf=glob.glob(P+x['mask']+'/dmost/telluric_'+m['maskname'][0]+'_'+m['fname'][0]+'*.fits'); tflux=np.ones_like(w)
    if tf: tel=Table.read(tf[0]); tflux=np.interp(w,tel['wave'],nd.gaussian_filter1d(tel['flux'],lp,truncate=3))
    return w,f,iv,lp,tflux,obj
def model(w,f,iv,lp,tflux,tfile,v,npoly):
    pw,pf,*_=du.read_template_linear(os.environ['DEIMOS_RAW']+'templates/pheonix/'+tfile)
    mm=np.interp(w,pw*np.exp(v/2.997924e5),nd.gaussian_filter1d(pf,lp,truncate=3))*tflux
    cm,c2=ct.create_chi2_masks(w); p,_=ct.fit_continuum(w,f,iv,cm,mm,npoly); return mm*ct.faster_polyval(p,w)
CAT=[8498.0,8542.1,8662.1]
fig=plt.figure(figsize=(16,3.3*len(pick)),constrained_layout=True); gs=fig.add_gridspec(len(pick),3,width_ratios=[1.0,2.2,1.0])
for r,x in enumerate(pick):
    w,f,iv,lp,tflux,obj=load(x); T=x['T']; npoly=7 if x['sn_coadd']>100 else 5
    mods=[(T['file'][x['b']],T['v'][x['b']],'#8a8a8a','unrestricted'),(T['file'][x['a']],T['v'][x['a']],'#257de0','color-restricted')]
    M=[(model(w,f,iv,lp,tflux,fi,v,npoly),v,col,lab,fi) for fi,v,col,lab in mods]
    sm=lambda y: nd.gaussian_filter1d(y,1.0); good=iv>0
    v_other=x['vo']-x['vcorr']
    for c,(a,b,lines,tt) in enumerate([(6500,6640,[6562.8],'Hα'),(8470,8700,CAT,'Ca II triplet'),(8150,8230,[8183.3,8194.8],'Na I 8190')]):
        ax=fig.add_subplot(gs[r,c]); s=(w>a)&(w<b)
        hdr=f"{x['sys']} {x['mask']} {x['obj']}   S/N {x['sn']:.0f}   (g−r)₀ {x['gr']:.2f} → color Teff {x['tc']:.0f} K   |Δv| vs other masks: unrestricted {abs(x['dvb']):.0f}, restricted {abs(x['dva']):.0f} km/s"
        if s.sum()<20:
            ax.text(0.5,0.5,'outside coverage',ha='center',transform=ax.transAxes,color='0.5'); ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(hdr if c==1 else tt,loc='left',fontsize=9)
            if c==1:
                ax.text(0.5,0.35,'\n'.join(f"{lab}: {fi.split('lte_')[1].replace('_.fits','')}  v_obs {v:.0f}" for mm,v,col,lab,fi in M),ha='center',transform=ax.transAxes,fontsize=8)
            continue
        ax.plot(w[s],np.where(good,sm(f),np.nan)[s],color='#191919',lw=0.6,label='data')
        for mm,v,col,lab,fi in M: ax.plot(w[s],mm[s],color=col,lw=1.1,label=f"{lab}: {fi.split('lte_')[1].replace('_.fits','')}  v_obs {v:.0f}")
        for lam in lines:
            ax.axvline(lam*(1+v_other/2.997924e5),color='#f47230',ls=':',lw=1.1)
        lo,hi=np.nanpercentile(np.where(good,f,np.nan)[s],[1,99.5]); ax.set_ylim(lo-0.15*(hi-lo),hi+0.1*(hi-lo)); ax.set_xlim(a,b)
        ax.set_title(tt,loc='left',fontsize=9)
        if c==1:
            ax.legend(fontsize=7.5,frameon=False,loc='lower left')
            ax.set_title(hdr,loc='left',fontsize=9)
fig.text(0.995,0.002,'orange dotted: line positions at the velocity from the other masks of the same star',ha='right',fontsize=8,color='#555555')
fig.savefig(FIG+'b16_refit_spectra.png',dpi=100); print('picked',[(x['obj'],x['mask'],round(x['sn']),round(abs(x['dvb'])),round(abs(x['dva']))) for x in pick])
