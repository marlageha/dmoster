import pickle, numpy as np
from astropy.coordinates import SkyCoord
import astropy.units as u
R=pickle.load(open('s3_rows.pkl','rb'))
ra=np.array([r['ra'] for r in R]); dec=np.array([r['dec'] for r in R]); mk=np.array([r['mask'] for r in R])
ok=np.isfinite(ra)&np.isfinite(dec)
c=SkyCoord(ra[ok]*u.deg,dec[ok]*u.deg); ix=np.where(ok)[0]
i1,i2,d2,_=c.search_around_sky(c,1*u.arcsec)
i1=ix[i1]; i2=ix[i2]; keep=mk[i1]!=mk[i2]; i1,i2=i1[keep],i2[keep]
eE=np.array([r['eE'] for r in R]); ng=np.array([r['ngood'] for r in R])
refq=(ng>=2)&(eE<3)
vref=np.full(len(R),np.nan); eref=np.full(len(R),np.nan); nref=np.zeros(len(R),int)
for a,b in zip(i1,i2):
    if refq[b]:
        nref[a]+=1
        if not np.isfinite(eref[a]) or eE[b]<eref[a]: vref[a]=R[b]['vE']; eref[a]=eE[b]
print('slits with a repeat on another mask:',len(set(i1)),' with a precise reference:',np.sum(np.isfinite(vref)))
pickle.dump(dict(vref=vref,eref=eref),open('s3_ref.pkl','wb'))
