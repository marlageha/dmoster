import sys, numpy as np, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0,'/Users/marla.geha/claude-projects/dmoster')
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from dmost import dmost_utils as du
mk=sys.argv[1]; SB=sys.argv[2] if len(sys.argv)>2 else '/Users/marla.geha/data_pypeit_sandbox_velreview/'
n,_=du.read_dmost(SB+mk+f'/dmost/dmost_{mk}.fits'); o,_=du.read_dmost(f'/Users/marla.geha/data_pypeit_v1.9/{mk}/dmost/dmost_{mk}.fits')
star=o['marz_flag']<2; vo,eo,vn,en=o['dmost_v'],o['dmost_v_err'],n['dmost_v'],n['dmost_v_err']; sn=np.asarray(o['collate1d_SN'],float)
ho=star&(eo>0); hn=star&(en>0); b=ho&hn; dv=vn-vo; z=dv/np.hypot(eo,en); co=(o['coadd_flag']==1); cn=(n['coadd_flag']==1)
print(f'{mk}: both {b.sum()}')
for a,c in [(0,5),(5,10),(10,25),(25,1e4)]:
    q=b&(sn>a)&(sn<=c)
    if q.sum(): print(f'  S/N {a:g}-{c:g}: N {q.sum():3d}  median dv {np.median(dv[q]):+6.2f}  robust sd {1.4826*np.median(np.abs(dv[q]-np.median(dv[q]))):5.2f}  median err prod {np.median(eo[q]):5.2f} new {np.median(en[q]):5.2f}  median ratio new/prod {np.median(en[q]/eo[q]):.2f}')
for lab,q in [('gained',hn&~ho),('lost',ho&~hn)]:
    for i in np.where(q)[0]: print(f'  {lab:6s} {str(o["objname"][i]):12s} S/N {sn[i]:5.1f}  prod {vo[i]:8.1f} ± {eo[i]:5.1f}  new {vn[i]:8.1f} ± {en[i]:5.1f}  flag_neg_flux {n["flag_neg_flux"][i] if "flag_neg_flux" in n.colnames else "-"}')
fig,ax=plt.subplots(1,3,figsize=(16,4.6),constrained_layout=True)
for q,col,lab in [(b&~co&~cn,'#257de0','exposures in both'),(b&(co|cn),'#f47230','coadd in either')]:
    ax[0].errorbar(sn[q],dv[q],yerr=np.hypot(eo,en)[q],fmt='o',ms=4,color=col,ecolor=col,elinewidth=0.6,alpha=0.85,label=f'{lab} ({q.sum()})')
    ax[1].scatter(eo[q],en[q],s=16,color=col,label=lab)
ax[0].axhline(0,color='#8a8a8a',lw=0.8); ax[0].set_xscale('log'); ax[0].set_ylim(-15,15); ax[0].set_xlabel('coadd S/N'); ax[0].set_ylabel('v new − v production (km/s)'); ax[0].legend(frameon=False,fontsize=8)
big=b&(np.abs(dv)>15)
for i in np.where(big)[0]: ax[0].annotate(f'{o["objname"][i]} ({dv[i]:+.0f})',(sn[i],np.clip(dv[i],-14,14)),fontsize=7,xytext=(4,0),textcoords='offset points')
x=np.logspace(-0.3,1.7,10); ax[1].plot(x,x,color='#191919',lw=0.8); ax[1].set_xscale('log'); ax[1].set_yscale('log'); ax[1].set_xlabel('production error (km/s)'); ax[1].set_ylabel('new error (km/s)'); ax[1].legend(frameon=False,fontsize=8)
ax[2].hist(np.clip(z[b],-5,5),bins=np.linspace(-5,5,41),color='#257de0'); ax[2].set_xlabel('(v new − v prod) / combined error'); ax[2].set_ylabel('stars')
for a in ax: a.spines[['top','right']].set_visible(False)
fig.suptitle(f'{mk}: new code vs production ({b.sum()} stars with both velocities)',x=0.01,ha='left',fontsize=11)
out=f'/Users/marla.geha/claude-projects/dmoster/velocity_review_figs/compare_{mk}.png'; fig.savefig(out,dpi=100); print(out)
