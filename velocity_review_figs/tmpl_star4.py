import sys, os, numpy as np
os.environ.setdefault('DEIMOS_RAW','/Users/marla.geha/Dropbox/DEIMOS/')
sys.path.insert(0,'/Users/marla.geha/claude-projects/dmoster'); sys.path.insert(0,'/Users/marla.geha/claude-projects')
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from dmost import dmost_utils
from dmost.core import dmost_chi2_template as c
RAW=os.environ['DEIMOS_RAW']; D='/Users/marla.geha/data_pypeit_v1.9/scl6/'
slits,mask=dmost_utils.read_dmost(D+'dmost/dmost_scl6.fits'); i=44
w,f,iv,tf=np.load('scl6_spec.npy'); iv2=np.load('scl6_fix.npy')[0]
lp=np.mean(slits['fit_lsf_corr'][i][slits['fit_lsf_corr'][i]>0])/0.02
P=RAW+'templates/pheonix/grid2/'
mo=c.single_stellar_template(P+'dmost_lte_7000_5.0_-2.0_.fits',w,f,iv,lp,-430.0,5,tflux=tf)
mn=c.single_stellar_template(P+'dmost_lte_6000_5.0_-0.5_.fits',w,f,iv2,lp,98.8,5,tflux=tf)
bad=(f*np.sqrt(iv))<-5; clip=(iv2==0)&(iv>0)&~bad
INK,INK2,OLD,NEW,BAD='#191919','#666666','#f47230','#257de0','#ec4647'
lo_=lambda v:f"v_obs {v:+.0f} km/s"
fig=plt.figure(figsize=(13,8.5),constrained_layout=True); gs=fig.add_gridspec(2,3)
ax0=fig.add_subplot(gs[0,:])
def draw(ax,xl=None,leg=False):
    ax.plot(w,f,color=INK,lw=0.6,label='data (collate1d coadd)')
    ax.plot(w,mo,color=OLD,lw=1.2,label='stored: T7000, log g 5.0, [Fe/H] −2.0, v_obs −430, χ² 6.83')
    ax.plot(w,mn,color=NEW,lw=1.2,label='fixed: T6000, log g 5.0, [Fe/H] −0.5, v_obs +99, χ² 1.72')
    ax.plot(w[bad],f[bad],'o',ms=8,mfc='none',mec=BAD,mew=1.8,label='2 negative-flux pixels (−87σ, −112σ)')
    if xl:
        m=(w>xl[0])&(w<xl[1])&~bad; ax.set_xlim(*xl); lo,hi=np.percentile(f[m],[0.5,99.5]); ax.set_ylim(min(lo-0.1*(hi-lo),-70 if bad[(w>xl[0])&(w<xl[1])].any() else 1e9),hi+0.15*(hi-lo))
    for s in ['top','right']: ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK2,labelsize=9); ax.grid(alpha=0.15)
draw(ax0); m=~bad; lo,hi=np.percentile(f[m],[0.5,99.5]); ax0.set_ylim(-70,hi+0.3*(hi-lo))
ax0.legend(loc='upper left',fontsize=9,frameon=False,ncol=2)
ax0.set_title('scl6 1011179 (collate1d S/N 22, observed frame)',loc='left',fontsize=11,color=INK)
ax0.set_xlabel('Wavelength (Å, air, observed)',color=INK2); ax0.set_ylabel('Counts',color=INK2)
for k,(xl,t) in enumerate([((6535,6585),'Hα: stored fit lands Hα on the bad pixels'),((8475,8690),'Ca II triplet'),((7660,7720),'K I 7665/7699')]):
    ax=fig.add_subplot(gs[1,k]); draw(ax,xl); ax.set_title(t,loc='left',fontsize=10,color=INK); ax.set_xlabel('Wavelength (Å)',color=INK2)
    for lam in {0:[6562.8],1:[8498.0,8542.1,8662.1],2:[7664.9,7699.0]}[k]:
        ax.axvline(lam*(1-430.0/2.998e5),color=OLD,ls=':',lw=1); ax.axvline(lam*(1+98.8/2.998e5),color=NEW,ls=':',lw=1)
out='/Users/marla.geha/claude-projects/dmoster/velocity_review_figs/tmpl_scl6_1011179.png'; fig.savefig(out,dpi=130); print(out)
