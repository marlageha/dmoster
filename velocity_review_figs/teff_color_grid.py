import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R=np.load('b16_rows.npy'); c=np.load('b16_coef.npy')
SYS=[('Dra','dSph'),('UMi','dSph'),('Leo1','dSph'),('For','dSph'),('Scl','dSph'),('CVn1','dSph'),('Herc','UFD'),('Seg1','UFD'),
     ('UMa2','UFD'),('N7089','GC'),('N7078','GC'),('N2419','GC'),('Pal13','GC'),('N205','M31 sat.'),('And2','M31 sat.'),('LeoA','dIrr')]
BINS=[(0,5,'S/N < 5'),(5,10,'5–10'),(10,20,'10–20'),(20,50,'20–50'),(50,1e9,'> 50')]
COL=['#cfe0f5','#9bc2ef','#5a9be6','#257de0','#0b3e86']
fig,axs=plt.subplots(4,4,figsize=(17,15),constrained_layout=True,sharex=True,sharey=True)
xx=np.linspace(-0.3,1.8,200); rng=np.random.default_rng(0)
for ax,(sy,kind) in zip(axs.flat,SYS):
    s=R['sys']==sy; jit=rng.uniform(-70,70,len(R))
    for (a,b,lab),col in zip(BINS,COL):
        m=s&(R['sn']>=a)&(R['sn']<b)
        ax.scatter(R['gr'][m],R['teff'][m]+jit[m],s=10,color=col,edgecolor='#555555',lw=0.2,label=lab)
    ax.plot(xx,np.polyval(c,xx),color='#191919',lw=1.0)
    hi=s&(R['sn']>=20); dT=R['teff']-np.polyval(c,np.clip(R['gr'],-0.3,1.8))
    ax.set_title(f'{sy} ({kind})  N={s.sum()}   outliers (>900 K): {100*np.mean(np.abs(dT[s])>900):.0f}%, at S/N≥20: {100*np.mean(np.abs(dT[hi])>900) if hi.sum() else 0:.0f}%',loc='left',fontsize=8.5)
    ax.set_xlim(-0.35,1.8); ax.set_ylim(2300,8400); ax.spines[['top','right']].set_visible(False)
for ax in axs[-1]: ax.set_xlabel('(g − r)$_0$')
for ax in axs[:,0]: ax.set_ylabel('template Teff (K)')
h,l=axs[0,0].get_legend_handles_labels(); fig.legend(h,l,loc='outside upper right',ncol=5,frameon=False,title='per-mask S/N  (Teff jittered ±70 K; line: all-system cubic fit)',fontsize=9,title_fontsize=9)
fig.savefig('/Users/marla.geha/claude-projects/dmoster/velocity_review_figs/teff_color_by_SN_systems.png',dpi=90)
