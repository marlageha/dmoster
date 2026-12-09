# Spectra + fits for the 3 stars whose velocity changes completely when the coadd is dropped (velocity review S3).
import sys; sys.path.insert(0,'/Users/marla.geha/claude-projects/dmoster/velocity_review_figs')
from b16_spectra_lib import *
SB='/Users/marla.geha/data_pypeit_sandbox_velreview/'
stars=[('scl6','1011179',None),('7089l2','An08-B9487',None),('del1A','SERENDIP',304.7)]
fig,axs=plt.subplots(len(stars),3,figsize=(18,3.4*len(stars)),constrained_layout=True,gridspec_kw=dict(width_ratios=[2.2,1,0.8]))
for row,(mk,name,vprod) in enumerate(stars):
    n,mn=du.read_dmost(SB+mk+f'/dmost/dmost_{mk}.fits'); o,mo=du.read_dmost(P+mk+f'/dmost/dmost_{mk}.fits')
    nm=np.char.strip(np.asarray(o['objname']).astype(str)); c=np.where(nm==name)[0]
    if vprod is not None: c=c[np.argmin(np.abs(o['dmost_v'][c]-vprod))]
    i=int(np.atleast_1d(c)[0]); vh=np.mean(mn['vhelio'])
    w,f,iv,lp,tflux,obj=load(dict(mask=mk,slit=i)); g=iv>0
    mods=[]
    for lab,s,col in [('production',o,'#f47230'),('new',n,'#257de0')]:
        tf=str(s['chi2_tfile'][i]).strip(); vobs=s['dmost_v'][i]-vh
        mods.append((col,model(w,f,iv,lp,tflux,tf,vobs,5),vobs))
    lo,hi=np.percentile(f[g],[1,99.5]); pad=0.15*(hi-lo)
    for cc,(a,b) in enumerate([(w.min(),w.max()),(8470,8690),(6520,6610)]):
        ax=axs[row,cc]; q=(w>=a)&(w<=b)
        ax.plot(w[q],np.where(g[q],f[q],np.nan),color='#191919',lw=0.5)
        for col,mm,vobs in mods:
            ax.plot(w[q],mm[q],color=col,lw=0.9 if cc else 0.6,alpha=0.9)
            if cc>0:
                for L in ([8498.02,8542.09,8662.14] if cc==1 else [6562.8]): ax.axvline(L*(1+vobs/2.998e5),color=col,lw=0.7,ls=':')
        ax.set_xlim(a,b); ax.set_ylim(lo-pad,hi+pad); ax.spines[['top','right']].set_visible(False); ax.tick_params(labelsize=7)
    def ex(s): return ' '.join(f"{v:.0f}±{(e84-e16)/2:.1f}{'✓' if gd==1 else '✗'}" for v,e16,e84,gd in zip(s['emcee_v'][i],s['emcee_v_err16'][i],s['emcee_v_err84'][i],s['emcee_good'][i]))
    def co(s): return f"coadd {s['coadd_v'][i]:.0f}±{(s['coadd_v_err84'][i]-s['coadd_v_err16'][i])/2:.1f}{'✓' if s['coadd_good'][i]==1 else '✗'}" if s['coadd_v'][i]>-998 else 'no coadd fit'
    tn=lambda s: str(s['chi2_tfile'][i]).split('/')[-1][10:-6]
    t=f"{mk} {name} (slit {i})  S/N {o['collate1d_SN'][i]:.1f}, per-exposure S/N {' '.join(f'{x:.1f}' for x in o['SN'][i])}, marz_flag {o['marz_flag'][i]}\nPROD v {o['dmost_v'][i]:.1f}±{o['dmost_v_err'][i]:.1f} [{tn(o)}] exp {ex(o)}; {co(o)}\nNEW  v {n['dmost_v'][i]:.1f}±{n['dmost_v_err'][i]:.1f} [{tn(n)}] exp {ex(n)}; {co(n)}"
    axs[row,0].set_title(t,loc='left',fontsize=8)
    axs[row,1].set_title('Ca triplet (orange production, blue new)',loc='left',fontsize=7); axs[row,2].set_title('Hα',loc='left',fontsize=7)
    print(t.replace('\n',' | '))
fig.savefig(FIG+'switched_stars.png',dpi=72); print(FIG+'switched_stars.png')
