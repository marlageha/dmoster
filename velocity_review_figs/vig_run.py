import sys, os, glob, pickle, time, numpy as np
sys.path.insert(0,'/private/tmp/claude-502/s/714113739337/scratchpad/vreview')
from multiprocessing import get_context
def one(mk):
    import vig_measure
    try: return mk, vig_measure.measure_mask(mk), ''
    except Exception as e: return mk, [], type(e).__name__+': '+str(e)[:80]
if __name__=='__main__':
    P='/Users/marla.geha/data_pypeit_v1.9/'
    masks=sorted(d.rstrip('/').split('/')[-2] for d in glob.glob(P+'*/Science/'))
    masks=[m for m in masks if os.path.exists(P+m+'/dmost/dmost_'+m+'.fits')]
    rng=np.random.default_rng(3); pick=sorted(rng.choice(masks,80,replace=False))
    print(len(masks),'masks with Science; sampling',len(pick),flush=True)
    rows=[]; t0=time.time(); bad=[]
    with get_context('spawn').Pool(8) as pool:
        for k,(mk,r,err) in enumerate(pool.imap_unordered(one,pick)):
            rows+=r; bad+=[(mk,err)] if err else []
            if (k+1)%10==0: print(f'{k+1}/{len(pick)} masks, {len(rows)} slit-exposures, {time.time()-t0:.0f} s',flush=True)
    pickle.dump(rows,open('vig_rows.pkl','wb')); print('finished',len(rows),'errors',bad[:5],flush=True)
