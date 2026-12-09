# Which pixels does bad_pixels() mask on the three switched stars? (coadd spectra; orange ticks = masked)
import sys; sys.path.insert(0,'/Users/marla.geha/claude-projects/dmoster/velocity_review_figs')
from b16_spectra_lib import *
stars=[('scl6',44),('7089l2',139),('del1A',58)]
fig,axs=plt.subplots(len(stars)*2,1,figsize=(18,13),constrained_layout=True)
for k,(mk,i) in enumerate(stars):
    s,m=du.read_dmost(P+mk+'/dmost/dmost_'+mk+'.fits'); obj=s[i]
    h=fits.open(P+mk+'/collate1d_flex/'+obj['collate1d_filename'])
    w,f,iv,SN=du.load_coadd_collate1d(obj,h); L=du.vignetting_limits(obj,0,w); w,f,iv=w[L],f[L],iv[L]
    f,iv=du.correct_chip_gap(obj['chip_gap_corr_collate1d'],np.median(obj['chip_gap_b']),w,f,iv)
    w,f,iv=[np.asarray(z,float) for z in (w,f,iv)]
    bad=du.bad_pixels(f,iv); sig=1/np.sqrt(np.where(iv>0,iv,np.nan))
    ref=nd.percentile_filter(f,90,101,mode='nearest'); med=nd.median_filter(f,101,mode='nearest')
    dn=(f-med)/sig < -5
    print(f'{mk} slit {i}: {len(f)} px, ivar=0 {np.sum(iv<=0)}, masked by bad_pixels {bad.sum()} (neg {np.sum(f*np.sqrt(np.clip(iv,0,None))<-5)}), |flux-median|>5 sigma below {np.nansum(dn)}, median sigma {np.nanmedian(sig):.1f}, median flux {np.median(f):.0f}')
    for j,(a,b) in enumerate([(w.min(),w.max()),(8300,8800)]):
        ax=axs[2*k+j]; q=(w>=a)&(w<=b)
        ax.plot(w[q],f[q],color='#191919',lw=0.5); ax.plot(w[q],ref[q],color='#257de0',lw=0.8,label='running 90th pct'); ax.plot(w[q],med[q],color='#2a9d4b',lw=0.8,label='running median')
        ax.plot(w[q][bad[q]],f[q][bad[q]],'o',ms=3,color='#f47230',label='masked by bad_pixels')
        ax.fill_between(w[q],med[q]-5*sig[q],med[q]+5*sig[q],color='#257de0',alpha=0.12,lw=0,label='median ± 5σ')
        lo,hi=np.nanpercentile(f[q],[0.5,99.5]); ax.set_ylim(lo-0.2*(hi-lo),hi+0.2*(hi-lo)); ax.set_xlim(a,b)
        ax.set_title(f'{mk} slit {i} {obj["objname"]}  coadd S/N {obj["collate1d_SN"]:.1f}' if j==0 else '8300–8800 Å',loc='left',fontsize=9)
        ax.spines[['top','right']].set_visible(False); ax.tick_params(labelsize=7)
        if k==0 and j==0: ax.legend(fontsize=7,ncol=4,frameon=False)
fig.savefig(FIG+'badpix_look.png',dpi=72); print(FIG+'badpix_look.png')
