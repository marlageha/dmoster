# Old (main) vs new template solver on one star's collate1d coadd; plot both best models on the spectrum.
import sys, os, glob, importlib.util, numpy as np
os.environ.setdefault('DEIMOS_RAW','/Users/marla.geha/Dropbox/DEIMOS/')
sys.path.insert(0,'/Users/marla.geha/claude-projects/dmoster'); sys.path.insert(0,'/Users/marla.geha/claude-projects')
from astropy.io import fits
from astropy.table import Table
import scipy.ndimage as nd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
import matplotlib.backends.backend_pdf
from dmost import dmost_utils
from dmost.core import dmost_chi2_template as new
spec=importlib.util.spec_from_file_location('old_ct','/private/tmp/claude-502/s/714113739337/scratchpad/vreview/old_chi2_template.py'); old=importlib.util.module_from_spec(spec); spec.loader.exec_module(old)
mk,name,out=sys.argv[1],sys.argv[2],sys.argv[3]
D=f'/Users/marla.geha/data_pypeit_v1.9/{mk}/'; RAW=os.environ['DEIMOS_RAW']
slits,mask=dmost_utils.read_dmost(D+f'dmost/dmost_{mk}.fits')
i=[k for k in range(len(slits)) if str(slits['objname'][k]).strip()==name][0]
pdf=matplotlib.backends.backend_pdf.PdfPages('/private/tmp/claude-502/s/714113739337/scratchpad/vreview/junk_qa.pdf')
h=fits.open(D+'collate1d_flex/'+slits['collate1d_filename'][i])
def prep(flex):
    o=slits[i:i+1].copy()[0]
    w,f,iv,SN=dmost_utils.load_coadd_collate1d(o,h,flexure=flex); L=dmost_utils.vignetting_limits(o,0,w); w,f,iv=w[L],f[L],iv[L]
    f,iv=dmost_utils.correct_chip_gap(o['chip_gap_corr_collate1d'],np.median(o['chip_gap_b']),w,f,iv)
    return o,w,f,iv,np.mean(o['fit_lsf_corr'][o['fit_lsf_corr']>0])/0.02
# OLD: main code, flexure applied twice, -500..490 grid, no telluric, log grid
o,w,f,iv,lp=prep(1)
ffo,fo,_=old.chi2_best_template(o,w,f,iv,lp,np.arange(-500,500,10),pdf,plot=0)
mold=old.single_stellar_template(ffo,w,f,iv,lp,fo['chi2_v'],7 if o['collate1d_SN']>100 else 5)
W_old,F_old,IV_old=w,f,iv
# NEW
o2,w2,f2,iv2,lp2=prep(0)
tel=Table.read(glob.glob(D+'dmost/telluric_'+mask['maskname'][0]+'_'+mask['fname'][0]+'*.fits')[0])
tf=np.interp(w2,tel['wave'],nd.gaussian_filter1d(tel['flux'],lp2,truncate=3))
ffn,fn,_=new.chi2_best_template(o2,w2,f2,iv2,lp2,np.arange(-800,801,10),pdf,plot=0,tflux=tf)
mnew=new.single_stellar_template(ffn,w2,f2,iv2,lp2,fn['chi2_v'],7 if o2['collate1d_SN']>100 else 5,tflux=tf)
vh=np.mean(mask['vhelio'])
lab=lambda r: f"T{r['chi2_teff']:.0f}, log g {r['chi2_logg']:.1f}, [Fe/H] {r['chi2_feh']:+.1f}; v_obs {r['chi2_v']:.1f}; chi2 {r['chi2_tchi2']:.2f}"
print('stored :',f"T{slits['chi2_teff'][i]:.0f} g{slits['chi2_logg'][i]} {slits['chi2_feh'][i]} v_obs {slits['chi2_v'][i]} chi2 {slits['chi2_tchi2'][i]:.2f}")
print('old    :',lab(fo)); print('new    :',lab(fn))
print('final dmost_v (helio) %.1f -> v_obs %.1f; emcee_v_obs per exposure %s'%(slits['dmost_v'][i],slits['dmost_v'][i]-vh+0.1,np.round(slits['emcee_v'][i]-np.array(mask['vhelio'])+0.1,1)))
# PLOT
INK,INK2,OLD,NEW='#191919','#666666','#f47230','#257de0'
cm,c2=new.create_chi2_masks(w2)
fig=plt.figure(figsize=(13,8.5),constrained_layout=True)
gs=fig.add_gridspec(2,3,height_ratios=[1,1])
ax0=fig.add_subplot(gs[0,:])
panels=[(fig.add_subplot(gs[1,0]),(6500,6650),'H-alpha region'),(fig.add_subplot(gs[1,1]),(8150,8230),'Na I 8183/8195'),(fig.add_subplot(gs[1,2]),(8450,8700),'Ca II triplet')]
def draw(ax,xl=None):
    ax.plot(w2,f2,color=INK,lw=0.6,label='data (coadd)')
    ax.plot(W_old,mold,color=OLD,lw=1.2,label='old: '+lab(fo))
    ax.plot(w2,mnew,color=NEW,lw=1.2,label='new: '+lab(fn))
    if xl is not None:
        m=(w2>xl[0])&(w2<xl[1]); ax.set_xlim(*xl)
        lo,hi=np.percentile(f2[m],[0.5,99.5]); ax.set_ylim(lo-0.1*(hi-lo),hi+0.15*(hi-lo))
    for s_ in ['top','right']: ax.spines[s_].set_visible(False)
    ax.tick_params(colors=INK2,labelsize=9); ax.grid(alpha=0.15)
draw(ax0)
m=c2; lo,hi=np.percentile(f2[m],[0.5,99.5]); ax0.set_ylim(lo-0.1*(hi-lo),hi+0.25*(hi-lo))
# shade chi2 windows
edges=np.flatnonzero(np.diff(np.r_[0,c2.astype(int),0]))
for a_,b_ in zip(edges[::2],edges[1::2]): ax0.axvspan(w2[a_],w2[min(b_,len(w2)-1)],color='#efefef',zorder=0,lw=0)
ax0.legend(loc='upper left',fontsize=9,frameon=False,ncol=1)
ax0.set_title(f"{mk} {name}  (collate1d S/N {o2['collate1d_SN']:.0f}; observed frame; grey = chi2 windows)",loc='left',fontsize=11,color=INK)
ax0.set_xlabel('Wavelength (Å, air, observed)',color=INK2); ax0.set_ylabel('Counts',color=INK2)
for ax,xl,t in panels:
    # shift zoom windows by the star's observed velocity so the lines are centred
    v=fn['chi2_v']; xs=(xl[0]*(1+v/2.998e5),xl[1]*(1+v/2.998e5)); draw(ax,xs); ax.set_title(t+' (shifted to new v)',loc='left',fontsize=10,color=INK)
    ax.set_xlabel('Wavelength (Å)',color=INK2)
fig.savefig(out,dpi=130); print('wrote',out)
