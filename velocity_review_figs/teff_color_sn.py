import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R=np.load('b16_rows.npy'); c=np.load('b16_coef.npy')
BINS=[(0,5,'S/N < 5'),(5,10,'5–10'),(10,20,'10–20'),(20,50,'20–50'),(50,1e9,'> 50')]
COL=['#cfe0f5','#9bc2ef','#5a9be6','#257de0','#0b3e86']   # one hue, light -> dark with S/N
fig,axs=plt.subplots(1,2,figsize=(15,6),constrained_layout=True,sharey=True)
xx=np.linspace(-0.3,1.8,200)
ax=axs[0]; sel=R['sys']=='Del1'
for (a_,b_,lab),col in zip(BINS,COL):
    m=sel&(R['sn']>=a_)&(R['sn']<b_)
    ax.scatter(R['gr'][m],R['teff'][m],s=24,color=col,edgecolor='#555555',lw=0.3,label=f'{lab} ({m.sum()})')
ax.plot(xx,np.polyval(c,xx),color='#191919',lw=1.2,label='cubic fit (all systems, S/N > 10)')
ax.set_title('Del1 (all masks): each star-mask measurement',loc='left',fontsize=10)
ax=axs[1]
teffs=[t for t in np.unique(R['teff']) if t%500==0 and np.sum(R['teff']==t)>50]
for k,((a_,b_,lab),col) in enumerate(zip(BINS,COL)):
    off=(k-2)*70
    for t in teffs:
        m=(R['teff']==t)&(R['sn']>=a_)&(R['sn']<b_)
        if m.sum()<10: continue
        q=np.percentile(R['gr'][m],[16,50,84])
        ax.plot([q[0],q[2]],[t+off,t+off],color=col,lw=2.2,solid_capstyle='round')
        ax.plot(q[1],t+off,'o',color=col,mec='#555555',mew=0.4,ms=6,label=f'{lab}' if t==teffs[0] else None)
ax.plot(xx,np.polyval(c,xx),color='#191919',lw=1.2)
ax.set_title(f'All {len(set(R["sys"]))} systems: median (g−r)$_0$ and 16–84% per template Teff, by S/N',loc='left',fontsize=10)
for ax in axs:
    ax.set_xlim(-0.3,1.8); ax.set_ylim(2300,8400); ax.set_xlabel('(g − r)$_0$'); ax.spines[['top','right']].set_visible(False)
    ax.legend(frameon=False,fontsize=8.5,loc='upper right',title='per-mask S/N',title_fontsize=8.5)
axs[0].set_ylabel('template Teff (K)')
fig.savefig('/Users/marla.geha/claude-projects/dmoster/velocity_review_figs/teff_color_by_SN.png',dpi=110)
