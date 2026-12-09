import sys, os, json, pickle, numpy as np, warnings; warnings.filterwarnings('ignore')
os.environ.setdefault('DEIMOS_RAW','/Users/marla.geha/Dropbox/DEIMOS/')
sys.path.insert(0,'/Users/marla.geha/claude-projects/dmoster'); sys.path.insert(0,'/Users/marla.geha/claude-projects')
sys.path.insert(0,'/private/tmp/claude-502/s/714113739337/scratchpad/vreview')
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import scipy.ndimage as nd
from astropy.io import fits
from dmost import dmost_utils as du
import vig_measure as vm
PROP=json.load(open('/private/tmp/claude-502/s/714113739337/scratchpad/vreview/vig_proposal_allmasks.json')); MARGIN=25.
FLOOR=10.
def new_trim(det,xpos):
    sg={'MSC01':-1,'MSC04':1}.get(det)
    out={}
    for side in ('blue','red'):
        if sg is None: out[side]=0.; continue
        p=PROP[f'{det}_{side}_T0.8']; v=p['A']*max(0,sg*(xpos-p['x0'])/1000.)**p['p']
        out[side]=v+MARGIN if v>10 else 0.
    return out
R=pickle.load(open('/private/tmp/claude-502/s/714113739337/scratchpad/vreview/vig_rows_all.pkl','rb'))
edge={(r['mask'],r['slit'],r['exp']):r for r in R}
def panel(ax,mk,nm,j=0,why=''):
    P=f'/Users/marla.geha/data_pypeit_v1.9/{mk}/'
    s,m=du.read_dmost(P+f'dmost/dmost_{mk}.fits'); h=fits.open(P+'Science/'+m['spec1d_filename'][j])
    ii=int(nm[1:]) if nm.startswith('#') else [k for k in range(len(s)) if str(s['objname'][k]).strip()==nm][0]; x=s[ii]
    w,f,iv,sky=du.load_spectrum(x,j,h); w,f,iv,sky=[np.asarray(z,float) for z in (w,f,iv,sky)]; o=np.argsort(w); w,f,iv,sky=w[o],f[o],iv[o],sky[o]
    L=du.vignetting_limits(x,j,w); cb,cr=w[L].min(),w[L].max()
    det=vm.dec(x['det'][j]); xp=float(x['spat_pixpos'][j]); t=new_trim(det,xp); nb,nr=w.min()+t['blue'],min(w.max()-t['red'],9600.)
    fs=nd.median_filter(f,41,mode='nearest'); mid=(w>w.min()+700)&(w<w.max()-700); norm=np.nanmedian(fs[mid])
    ax.plot(w,f/norm,color='#d0d0d0',lw=0.4,zorder=1)
    ax.plot(w,fs/norm,color='#191919',lw=1.0,label='star flux (41-px median)',zorder=3)
    ss=nd.median_filter(sky,41,mode='nearest'); ax.plot(w,0.25*ss/np.nanmedian(ss[mid]),color='#9bc2ef',lw=0.8,label='sky (scaled ×0.25)',zorder=2)
    e=edge.get((mk,ii,j))
    ax.axvspan(w.min(),cb,color='#f47230',alpha=0.10,lw=0); ax.axvspan(cr,w.max(),color='#f47230',alpha=0.10,lw=0)
    ax.axvline(cb,color='#f47230',lw=1.6,ls='--',label=f'current: {cb:.0f}–{cr:.0f}'); ax.axvline(cr,color='#f47230',lw=1.6,ls='--')
    ax.axvline(nb,color='#257de0',lw=1.6,label=f'proposal (all-slit xpos fit + 25 Å): {nb:.0f}–{nr:.0f}'); ax.axvline(nr,color='#257de0',lw=1.6)
    if e is not None and np.isfinite(e['b0.8']):
        ax.plot([e['b0.8'],e['r0.8']],[1.42,1.42],'v',color='#7a3fb0',ms=8,label=f"this slit's measured 80% edge: {e['b0.8']:.0f}–{e['r0.8']:.0f}")
    ax.axhline(0.8,color='0.75',lw=0.6,ls=':')
    ax.set_ylim(0,1.5); ax.set_xlim(w.min()-15,w.max()+15)
    ax.set_title(f"{mk} {x['objname'] if not nm.startswith('#') else nm}   {det} xpos {xp:.0f}   S/N {x['SN'][j]:.0f}   {why}",loc='left',fontsize=9.5)
    ax.legend(fontsize=7.2,frameon=False,loc='lower center',ncol=3)
    ax.spines[['top','right']].set_visible(False)
if __name__=='__main__':
    cases=json.load(open(sys.argv[1])); out=sys.argv[2]
    fig,axs=plt.subplots(len(cases),1,figsize=(15,2.9*len(cases)),constrained_layout=True)
    for ax,(mk,nm,why) in zip(np.atleast_1d(axs),cases): panel(ax,mk,nm,0,why)
    fig.savefig(out,dpi=85); print(out)
