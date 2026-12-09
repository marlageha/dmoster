import sys, os, glob, numpy as np
os.environ.setdefault('DEIMOS_RAW','/Users/marla.geha/Dropbox/DEIMOS/')
sys.path.insert(0,'/Users/marla.geha/claude-projects/dmoster'); sys.path.insert(0,'/Users/marla.geha/claude-projects')
import warnings; warnings.filterwarnings('ignore')
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from astropy.io import fits
from astropy.table import Table
import scipy.ndimage as nd
from dmost import dmost_utils as du
from dmost.core import dmost_chi2_template as c
SB='/Users/marla.geha/data_pypeit_sandbox_velreview/7089l2/'; P='/Users/marla.geha/data_pypeit_v1.9/7089l2/'
n,m=du.read_dmost(SB+'dmost/dmost_7089l2.fits'); o,_=du.read_dmost(P+'dmost/dmost_7089l2.fits')
name=sys.argv[1] if len(sys.argv)>1 else 'Stet-M2-S1426'
i=[k for k in range(len(n)) if str(n['objname'][k]).strip()==name][0]; x=n[i]
h=fits.open(P+'collate1d_flex/'+x['collate1d_filename'])
w,f,iv,SN=du.load_coadd_collate1d(x,h); L=du.vignetting_limits(x,0,w); w,f,iv=w[L],f[L],iv[L]
f,iv=du.correct_chip_gap(x['chip_gap_corr_collate1d'],np.median(x['chip_gap_b']),w,f,iv)
w,f,iv=[np.asarray(z,float) for z in (w,f,iv)]; bad=du.bad_pixels(f,iv); iv=du.mask_bad_pixels(f,iv)
lp=np.mean(x['fit_lsf_corr'][x['fit_lsf_corr']>0])/0.02
tel=Table.read(glob.glob(SB+'dmost/telluric_7089l2_'+m['fname'][0]+'*.fits')[0])
tf=np.interp(w,tel['wave'],nd.gaussian_filter1d(tel['flux'],lp,truncate=3))
cm,c2=c.create_chi2_masks(w)
def model(tfile,v):
    pw,pf,*_=du.read_template_linear(os.environ['DEIMOS_RAW']+'templates/pheonix/'+tfile.strip())
    mm=np.interp(w,pw*np.exp(v/2.997924e5),nd.gaussian_filter1d(pf,lp,truncate=3))*tf
    p,_=c.fit_continuum(w,f,iv,cm,mm,5); return mm*c.faster_polyval(p,w)
fits_=[(f"production: {o['chi2_tfile'][i].split('/')[-1].replace('dmost_lte_','').replace('_.fits','')}, v_obs = {o['chi2_v'][i]:.0f}",o['chi2_tfile'][i],o['chi2_v'][i],'#257de0'),
       (f"new: {n['chi2_tfile'][i].split('/')[-1].replace('dmost_lte_','').replace('_.fits','')}, v_obs = {n['chi2_v'][i]:.0f}",n['chi2_tfile'][i],n['chi2_v'][i],'#f47230')]
M=[(lab,model(t,v),v,col) for lab,t,v,col in fits_]
for lab,mm,v,col in M:
    print(lab,' reduced chi2 over chi2 pixels: %.3f'%(np.sum(((f-mm)**2*iv)[c2])/np.sum(c2&(iv>0))))
wins=[('Hα red wing',max(w.min(),6540),6700,[6562.8]),('O I 7772–7775',7740,7810,[7771.9,7774.2,7775.4]),('Paschen 8300–edge',8290,w.max(),[8323.4,8333.8,8345.6,8359.0,8374.5,8392.4,8413.3,8437.9])]
# where do the two models differ most? (data-independent check of which pixels can tell them apart)
d=np.abs(M[0][1]-M[1][1])*np.sqrt(iv); dd=np.convolve(d**2,np.ones(201),'same')
for a,b in [(6560,6700),(6700,6860),(6950,7150),(7300,7580),(7700,7850),(7850,8150),(8150,8290),(8290,8460)]:
    s_=(w>a)&(w<b); print(f'  {a}-{b}: sum (model difference/sigma)^2 = {np.sum(d[s_]**2):8.1f}   chi2 prod-new = {np.sum(((f-M[0][1])**2-(f-M[1][1])**2)[s_]*iv[s_]):+8.1f}')
fig=plt.figure(figsize=(15,9.5),constrained_layout=True); gs=fig.add_gridspec(3,3,height_ratios=[1.1,1,0.45])
ax0=fig.add_subplot(gs[0,:]); sm=lambda y: nd.median_filter(y,3)
mk=(iv>0)
ax0.plot(w,np.where(mk,f,np.nan),color='#191919',lw=0.5,label='data (coadd)')
for lab,mm,v,col in M: ax0.plot(w,mm,color=col,lw=1.0,label=lab,alpha=0.9)
ax0.set_xlim(w.min(),w.max())
for a,b in [(7740,7810),(8290,w.max())]: ax0.axvspan(a,b,color='0.9',zorder=0); lo,hi=np.nanpercentile(f[mk],[0.5,99.8]); ax0.set_ylim(lo-0.1*(hi-lo),hi+0.1*(hi-lo))
ax0.set_title(f"7089l2 {name}  S/N {x['collate1d_SN']:.1f}   production v = {o['dmost_v'][i]:.1f} ± {o['dmost_v_err'][i]:.1f}   new v = {n['dmost_v'][i]:.1f} ± {n['dmost_v_err'][i]:.1f} km/s (heliocentric)",loc='left',fontsize=11)
ax0.legend(loc='lower left',fontsize=9,frameon=False,ncol=3)
for k,(t,a,b,lines) in enumerate(wins):
    ax=fig.add_subplot(gs[1,k]); r=fig.add_subplot(gs[2,k],sharex=ax); s=(w>a)&(w<b)
    ax.plot(w[s],np.where(mk,f,np.nan)[s],color='#191919',lw=0.7)
    for lab,mm,v,col in M:
        ax.plot(w[s],mm[s],color=col,lw=1.2)
        r.plot(w[s],np.where(mk,(f-mm)*np.sqrt(iv),np.nan)[s],color=col,lw=0.6,alpha=0.8)
        for lam in lines: ax.axvline(lam*(1+v/2.997924e5),color=col,ls=':',lw=0.9)
    if bad[s].any(): ax.plot(w[s][bad[s]],np.full(bad[s].sum(),ax.get_ylim()[0]),'v',color='#c8102e',ms=5)
    ax.set_title(t,loc='left',fontsize=10); r.axhline(0,color='0.6',lw=0.6); r.set_ylim(-6,6); r.set_ylabel('resid / σ',fontsize=9); r.set_xlabel('wavelength (Å)')
out=f'/Users/marla.geha/claude-projects/dmoster/velocity_review_figs/b15_{name}.png'; fig.savefig(out,dpi=110); print(out)
