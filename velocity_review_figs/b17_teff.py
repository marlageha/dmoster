import sys, numpy as np, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0,'/Users/marla.geha/claude-projects/dmoster')
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from astropy.table import Table
from dmost import dmost_utils as du
MK=sys.argv[1]; SYS=sys.argv[2]
t=Table.read(f'/Users/marla.geha/data_pypeit_v1.9_flatprior_stage2/dmost_alldata/full_dmost_alldata_20261208_{SYS}.fits')
from astropy.coordinates import SkyCoord; import astropy.units as u
tc=SkyCoord(t['RA']*u.deg,t['DEC']*u.deg)
new,_=du.read_dmost(f'/Users/marla.geha/data_pypeit_sandbox_b17/{MK}/dmost/dmost_{MK}.fits')
old,_=du.read_dmost(f'/Users/marla.geha/data_pypeit_sandbox_velreview/{MK}/dmost/dmost_{MK}.fits')
oi={str(o).strip():i for i,o in enumerate(old['objname'])}
c=np.array([-1025.7,1928.2,-2728.7,6653.7])
rows=[]
nm=0
for s in new:
    o=str(s['objname']).strip()
    if s['chi2_teff']<=0 or not (s['RA']>0): continue
    d=tc.separation(SkyCoord(s['RA']*u.deg,s['DEC']*u.deg)).arcsec; k=int(np.argmin(d))
    if d[k]>1.0 or not (t['gmag_o'][k]>0 and t['rmag_o'][k]>0): continue
    if str(t['objname'][k]).strip()!=o: nm+=1
    j=oi.get(o); rows.append((o,t['gmag_o'][k]-t['rmag_o'][k],t['Pmem'][k],s['collate1d_SN'],s['chi2_teff'],old['chi2_teff'][j] if j is not None else np.nan,s['chi2_tfile'],old['chi2_tfile'][j] if j is not None else ''))
o,gr,pm,sn,tn,to,fn,fo=map(np.array,zip(*rows)); gr=gr.astype(float); sn=sn.astype(float); tn=tn.astype(float); to=to.astype(float)
print(f'{MK}: {len(rows)} stars matched by position (<1 arcsec) of {len(new)} slits; {nm} have a different catalog name')
fig,axs=plt.subplots(1,2,figsize=(13,5.3),sharey=True,constrained_layout=True)
xx=np.linspace(-0.3,1.5,200)
cmap=matplotlib.colors.ListedColormap(['#c6dbef','#6baed6','#2171b5','#08306b']); norm=matplotlib.colors.BoundaryNorm([0,5,10,25,1e4],4)
for ax,T,lab in [(axs[0],to,'new code, before B17'),(axs[1],tn,'with B17 (grid1 + color limit at S/N ≤ 10)')]:
    ax.fill_between(xx,np.polyval(c,xx)-900,np.polyval(c,xx)+900,color='0.93',zorder=0,label='all-system cubic ±900 K')
    ax.plot(xx,np.polyval(c,xx),color='#191919',lw=1)
    jit=(np.random.default_rng(1).random(len(T))-0.5)*120
    sc=ax.scatter(gr,T+jit,c=sn,cmap=cmap,norm=norm,s=[60 if p>0.5 else 26 for p in pm],edgecolor=['#f47230' if p>0.5 else 'white' for p in pm],lw=[1.4 if p>0.5 else 0.5 for p in pm],zorder=3)
    out=np.abs(T-np.polyval(c,gr))>900
    ax.set_title(f'{MK}: {lab}   ({out.sum()} of {len(T)} beyond ±900 K)',loc='left',fontsize=10)
    ax.set_xlabel('(g − r)$_0$'); ax.spines[['top','right']].set_visible(False); ax.set_xlim(-0.3,1.5)
axs[0].set_ylabel('template Teff (K), ±60 K jitter'); axs[0].legend(frameon=False,fontsize=8.5,loc='upper right')
cb=fig.colorbar(sc,ax=axs,ticks=[2.5,7.5,17.5,60],shrink=0.8); cb.ax.set_yticklabels(['S/N < 5','5–10','10–25','> 25']); cb.set_label('coadd S/N')
axs[1].scatter([],[],s=60,color='w',edgecolor='#f47230',lw=1.4,label='member (Pmem > 0.5)'); axs[1].legend(frameon=False,fontsize=8.5,loc='upper right')
out='/Users/marla.geha/claude-projects/dmoster/velocity_review_figs/teff_color_'+MK+'_b17.png'; fig.savefig(out,dpi=110); print(out)
srt=np.argsort(sn)
print(' objname           g-r    S/N  Pmem  preB17     B17       new template')
for i in srt:
    flag='  <-- hot' if tn[i]-np.polyval(c,gr[i])>900 else ('  <-- cool' if np.polyval(c,gr[i])-tn[i]>900 else '')
    print(f' {o[i]:16s} {gr[i]:5.2f} {sn[i]:6.1f} {pm[i]:5.2f} {to[i]:8.0f} {tn[i]:8.0f}  {fn[i].split("/")[-1].replace("dmost_lte_","").replace("_.fits","")} [{fn[i].split("/")[0]}]{flag}')
