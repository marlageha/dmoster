# del1A slit 58 SERENDIP: per-exposure spectra, sky and the collate1d coadd
import sys; sys.path.insert(0,'/Users/marla.geha/claude-projects/dmoster/velocity_review_figs')
from b16_spectra_lib import *
mk,i='del1A',58
s,m=du.read_dmost(P+mk+'/dmost/dmost_'+mk+'.fits'); obj=s[i]
print({k:obj[k] for k in ['objname','RA','DEC','serendip','slitname','spat_pixpos','det','SN','collate1d_SN','collate1d_filename','objid','rms_sky']} if 'rms_sky' in s.colnames else {k:obj[k] for k in ['objname','RA','DEC','serendip','spat_pixpos','det','SN','collate1d_SN','collate1d_filename','objid']})
nexp=len(m)
fig,axs=plt.subplots(nexp+2,1,figsize=(18,2.6*(nexp+2)),constrained_layout=True,sharex=True)
for e in range(nexp):
    ax=axs[e]
    try:
        h=fits.open(P+mk+'/Science/'+m['spec1d_filename'][e]); w,f,iv,sky=du.load_spectrum(obj,e,h)
    except Exception as ex: ax.set_title(f'exp {e}: {ex}',loc='left',fontsize=8); print(e,ex); continue
    w,f,iv,sky=[np.asarray(z,float) for z in (w,f,iv,sky)]; g=iv>0
    z=f[g]*np.sqrt(iv[g]); rs=1.4826*np.median(np.abs(z-np.median(z)))
    print(f'exp {e} {m["fname"][e]}: npix {len(f)} good {g.sum()}, median flux {np.median(f[g]):.1f}, median sigma {np.median(1/np.sqrt(iv[g])):.1f}, robust sd of flux/sigma {rs:.2f}, frac<-5sig {np.mean(z<-5):.3f}, median sky {np.median(sky):.0f}')
    ax.plot(w,f,color='#191919',lw=0.4,label='flux'); ax.plot(w,sky/np.nanmax(sky)*np.nanpercentile(f,99),color='#257de0',lw=0.4,alpha=0.6,label='sky (scaled)')
    ax.plot(w[g],5/np.sqrt(iv[g]),color='#f47230',lw=0.6,label='+5σ (stated)'); ax.plot(w[g],-5/np.sqrt(iv[g]),color='#f47230',lw=0.6)
    lo,hi=np.nanpercentile(f,[1,99]); ax.set_ylim(lo-0.3*(hi-lo),hi+0.3*(hi-lo))
    ax.set_title(f'exposure {e} ({m["fname"][e]}), S/N {obj["SN"][e]:.1f}, robust sd of flux/σ {rs:.1f}',loc='left',fontsize=9); ax.legend(fontsize=7,ncol=3,frameon=False,loc='upper right')
h=fits.open(P+mk+'/collate1d_flex/'+obj['collate1d_filename']); w,f,iv,SN=du.load_coadd_collate1d(obj,h); w,f,iv=[np.asarray(z,float) for z in (w,f,iv)]; g=iv>0
z=f[g]*np.sqrt(iv[g]); print(f'coadd: robust sd flux/sigma {1.4826*np.median(np.abs(z-np.median(z))):.2f}; collate1d header:', {k:h[0].header.get(k) for k in ['NSPEC','EXPTIME'] if k in h[0].header}, [hd.name for hd in h])
print('coadd SPEC1D files:',[h[0].header[k] for k in h[0].header if k.startswith('SPEC')][:10])
ax=axs[nexp]; ax.plot(w,f,color='#191919',lw=0.4); ax.plot(w[g],5/np.sqrt(iv[g]),color='#f47230',lw=0.6); ax.plot(w[g],-5/np.sqrt(iv[g]),color='#f47230',lw=0.6)
lo,hi=np.nanpercentile(f,[1,99]); ax.set_ylim(lo-0.3*(hi-lo),hi+0.3*(hi-lo)); ax.set_title('collate1d coadd (what the template and coadd fits use), ±5σ stated',loc='left',fontsize=9)
ax=axs[nexp+1]; q=(w>8450)&(w<8700); ax.plot(w,f,color='#191919',lw=0.6); ax.set_xlim(6400,9100)
ax.set_title('coadd, unscaled',loc='left',fontsize=9)
fig.savefig(FIG+'d1a_serendip.png',dpi=65); print(FIG+'d1a_serendip.png')
