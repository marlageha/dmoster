import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from astropy.table import Table
t=Table.read('/Users/marla.geha/data_pypeit_v1.9_flatprior_stage2/dmost_alldata/dmost_alldata_20261208_Del1.fits')
gr=np.asarray(t['gmag_o']-t['rmag_o']); T=np.asarray(t['tmpl_teff'],float); n=np.asarray(t['objname']).astype(str)
ok=(t['gmag_o']>0)&(t['rmag_o']>0)&(T>0)
c=np.polyfit(gr[ok],T[ok],3); res=T-np.polyval(c,gr); rs=1.4826*np.median(np.abs(res[ok]-np.median(res[ok])))
fig,ax=plt.subplots(figsize=(8,5.5),constrained_layout=True)
ax.scatter(gr[ok],T[ok],s=22,color='#8a8a8a',edgecolor='white',lw=0.5,label=f'Del1 stars ({ok.sum()})')
xx=np.linspace(gr[ok].min(),gr[ok].max(),200); ax.plot(xx,np.polyval(c,xx),color='#191919',lw=1.2,label=f'cubic fit, robust scatter {rs:.0f} K')
ax.fill_between(xx,np.polyval(c,xx)-750,np.polyval(c,xx)+750,color='0.92',zorder=0,label='±750 K')
for nm,lab in [('GaiaHalo1_4','targ9860_mem (GaiaHalo1_4)'),('targ13229_wide','targ13229_wide')]:
    i=np.where(n==nm)[0][0]; ax.scatter(gr[i],T[i],s=70,color='#257de0' if '9860' in lab else '#f47230',edgecolor='white',lw=1.2,zorder=5)
    ax.annotate(f'{lab}\ng−r {gr[i]:.2f}, {T[i]:.0f} K',(gr[i],T[i]),xytext=(12,6),textcoords='offset points',fontsize=9)
bad=ok&(np.abs(res)>900)
for k,i in enumerate(np.where(bad)[0]): ax.annotate(n[i],(gr[i],T[i]),xytext=(5,-10-9*(k%2)*(abs(T[i]-5000)<1)),textcoords='offset points',fontsize=7.5,color='#555555')
ax.set_xlabel('(g − r)$_0$'); ax.set_ylabel('template Teff (K)'); ax.legend(frameon=False,fontsize=9,loc='upper right')
ax.set_title('Del1: template Teff vs dereddened color (dmost_alldata_20261208_Del1)',loc='left',fontsize=10)
ax.spines[['top','right']].set_visible(False)
fig.savefig('/Users/marla.geha/claude-projects/dmoster/velocity_review_figs/teff_color_Del1.png',dpi=120)
