# Threshold test for the negative cut flux < -k * sigma_meas (sigma_meas: robust scatter about a 101-px running median)
import sys; sys.path.insert(0,'/Users/marla.geha/claude-projects/dmoster/velocity_review_figs')
from b16_spectra_lib import *
W=101; KS=[3,4,5,7]
REG={'A-band 7590-7700':(7590,7700),'B-band 6860-6960':(6860,6960)}
CAT=[8498.02,8542.09,8662.14]
rows=[]
def spectra(mk):
    s,m=du.read_dmost(P+mk+'/dmost/dmost_'+mk+'.fits')
    sci={e:fits.open(P+mk+'/Science/'+m['spec1d_filename'][e]) for e in range(len(m))}
    for i in range(len(s)):
        obj=s[i]
        try:
            h=fits.open(P+mk+'/collate1d_flex/'+obj['collate1d_filename']); w,f,iv,SN=du.load_coadd_collate1d(obj,h)
            L=du.vignetting_limits(obj,0,w); yield obj,'coadd',obj['collate1d_SN'],[np.asarray(z,float)[L] for z in (w,f,iv)]
        except Exception: pass
        for e in range(len(m)):
            if obj['SN'][e]<=0: continue
            try:
                w,f,iv,sky=du.load_spectrum(obj,e,sci[e]); L=du.vignetting_limits(obj,e,w)
                yield obj,'exp',obj['SN'][e],[np.asarray(z,float)[L] for z in (w,f,iv)]
            except Exception: pass
for mk in ['dra2','UMa2-1','CVnII-1','del1A','scl6','7089l2','Pal13-8','6624e']:
    for obj,kind,sn,(w,f,iv) in spectra(mk):
        g=iv>0
        if g.sum()<500: continue
        med=nd.median_filter(f,W,mode='nearest'); sm=1.4826*nd.median_filter(np.abs(f-med),W,mode='nearest')
        z=f/np.where(sm>0,sm,np.inf); zs=f*np.sqrt(np.clip(iv,0,None))
        v=obj['dmost_v'] if obj['dmost_v_err']>0 else 0
        reg={'CaT cores':np.zeros(len(w),bool)}
        for l in CAT: reg['CaT cores']|=np.abs(w-l*(1+v/2.998e5))<3
        for k,(a,b) in REG.items(): reg[k]=(w>a)&(w<b)
        r=dict(kind=kind,sn=sn,star=(obj['marz_flag']<2)&(obj['dmost_v_err']>0),npix=g.sum())
        for k in KS: r[f'all{k}']=np.sum(g&(z<-k)); r.update({f'{n}{k}':np.sum(g&q&(z<-k)) for n,q in reg.items()})
        r['allcur']=np.sum(g&(zs<-5)); r.update({f'{n}cur':np.sum(g&q&(zs<-5)) for n,q in reg.items()})
        r.update({f'n_{n}':np.sum(g&q) for n,q in reg.items()})
        rows.append(r)
import pickle; pickle.dump(rows,open('/private/tmp/claude-502/s/714113739337/scratchpad/vreview/badpix_thresh.pkl','wb'))
for kind in ['coadd','exp']:
    R=[r for r in rows if r['kind']==kind and r['star']]
    print(f'\n{kind} spectra of stars with velocities: {len(R)}')
    for lo,hi in [(0,5),(5,25),(25,1e9)]:
        Q=[r for r in R if lo<r['sn']<=hi]
        print(f'  S/N {lo:g}-{hi:g} (N {len(Q)}):')
        for k in ['cur']+KS:
            lab='current (stated σ)' if k=='cur' else f'measured {k}σ'
            tot=sum(r[f'all{k}'] for r in Q); npx=sum(r['npix'] for r in Q)
            print(f'     {lab:20s} masked {100*tot/npx:6.3f}% of pixels; spectra >5% masked {sum(r[f"all{k}"]/r["npix"]>0.05 for r in Q):3d};  '+'  '.join(f'{n} {sum(r[f"{n}{k}"] for r in Q)}/{sum(r[f"n_{n}"] for r in Q)}' for n in ['A-band 7590-7700','B-band 6860-6960','CaT cores']))
