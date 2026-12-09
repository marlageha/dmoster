import sys; sys.path.insert(0,'/Users/marla.geha/claude-projects/dmoster/velocity_review_figs')
from b16_spectra_lib import *
SB='/Users/marla.geha/data_pypeit_sandbox_velreview/'; mk='dra2'
n,mn=du.read_dmost(SB+mk+f'/dmost/dmost_{mk}.fits'); o,mo=du.read_dmost(P+mk+f'/dmost/dmost_{mk}.fits')
names=['669191','626521','631943','708790','704324','701214','719514','582687','592731']
idx=[int(np.where(np.char.strip(np.asarray(o['objname']).astype(str))==x)[0][0]) for x in names]
ser=np.where((o['marz_flag']<2)&(o['dmost_v_err']<=0)&(n['dmost_v_err']>0)&(np.char.strip(np.asarray(o['objname']).astype(str))=='SERENDIP'))[0]
idx+= [int(i) for i in ser]; label={i:'' for i in idx}
for i in idx[:2]: label[i]='changed'
for i in idx[2:7]+[int(j) for j in ser]: label[i]='gained'
for i in idx[7:9]: label[i]='lost'
vh=np.mean(mn['vhelio'])
fig,axs=plt.subplots(len(idx),3,figsize=(18,2.5*len(idx)),constrained_layout=True,gridspec_kw=dict(width_ratios=[2.2,1,0.8]))
for row,i in enumerate(idx):
    w,f,iv,lp,tflux,obj=load(dict(mask=mk,slit=i)); g=iv>0
    npoly=5
    mods=[]
    for lab,s,col in [('production',o,'#f47230'),('new',n,'#257de0')]:
        v=s['dmost_v'][i]; tf=str(s['chi2_tfile'][i]).strip()
        if tf=='' : continue
        vobs=(v-vh) if s['dmost_v_err'][i]>0 else s['chi2_v'][i]
        try: mods.append((lab,col,model(w,f,iv,lp,tflux,tf,vobs,npoly),vobs,v,s['dmost_v_err'][i],tf.split('/')[-1].replace('dmost_lte_','').replace('_.fits','')))
        except Exception as e: print(e)
    lo,hi=np.percentile(f[g],[1,99.5]); pad=0.15*(hi-lo)
    for c,(a,b) in enumerate([(w.min(),w.max()),(8470,8690),(6520,6610)]):
        ax=axs[row,c]; q=(w>=a)&(w<=b)
        ax.plot(w[q],np.where(g[q],f[q],np.nan),color='#191919',lw=0.5)
        for lab,col,mm,vobs,v,ve,tn in mods: ax.plot(w[q],mm[q],color=col,lw=0.9 if c else 0.6,alpha=0.9)
        if c==1:
            for lab,col,mm,vobs,v,ve,tn in mods:
                for L in [8498.02,8542.09,8662.14]: ax.axvline(L*(1+vobs/2.998e5),color=col,lw=0.6,ls=':')
        ax.set_xlim(a,b); ax.set_ylim(lo-pad,hi+pad); ax.spines[['top','right']].set_visible(False); ax.tick_params(labelsize=7)
    def ex(s): return ' '.join(f"{v:.0f}{'✓' if gd==1 else '✗'}" for v,gd in zip(s['emcee_v'][i],s['emcee_good'][i]))
    def co(s): return f"coadd {s['coadd_v'][i]:.0f}{'✓' if s['coadd_good'][i]==1 else '✗'}" if s['coadd_v'][i]>-998 else 'no coadd fit'
    t=f"dra2 {o['objname'][i]}  [{label[i]}]  S/N {o['collate1d_SN'][i]:.1f}   PROD: v {o['dmost_v'][i]:.1f}±{o['dmost_v_err'][i]:.1f}, {str(o['chi2_tfile'][i]).split('/')[-1][10:-6]}, exp {ex(o)}, {co(o)}"
    t2=f"NEW: v {n['dmost_v'][i]:.1f}±{n['dmost_v_err'][i]:.1f}, {str(n['chi2_tfile'][i]).split('/')[-1][10:-6]}, exp {ex(n)}, {co(n)}"
    axs[row,0].set_title(t+'\n'+t2,loc='left',fontsize=7.5)
    axs[row,1].set_title('Ca triplet (orange production, blue new)',loc='left',fontsize=7); axs[row,2].set_title('Hα',loc='left',fontsize=7)
    print(t,'|',t2)
fig.savefig(FIG+'dra2_changed_stars.png',dpi=72); print(FIG+'dra2_changed_stars.png')
