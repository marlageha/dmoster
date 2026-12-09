import pickle, numpy as np
R=pickle.load(open('tscan_eval.pkl','rb'))['R']; idx={(r['mask'],r['i']):r for r in R}
S=pickle.load(open('clip_sets2.pkl','rb')); res={(m,i):o for m,i,o in pickle.load(open('clip_res2.pkl','rb'))}
GC={'7078':-106.8,'6341':-120.5,'288':-44.8,'7089':-3.7,'scl6':111.4}
print('errors:',sum('err' in o for o in res.values()))
for name in ['old','bright','ctrl']:
    keys=[k for k in S[name] if 'err' not in res[k]]
    vo=np.array([[v for g,v in GC.items() if k[0].startswith(g)][0]-idx[k]['vhelio']+0.1 for k in keys])
    print(f'\n{name}: {len(keys)} stars')
    for mode in ['none','bad','clip']:
        v=np.array([res[k][mode][0] for k in keys]); chi=np.array([res[k][mode][1] for k in keys])
        print(f'   {mode:5s}: at cluster v (±30) {np.sum(np.abs(v-vo)<30):3d} | template chi2 median {np.median(chi):8.2f}, >100: {np.sum(chi>100)}')
    if name=='ctrl':
        d=np.array([res[k]['bad'][0]-res[k]['none'][0] for k in keys]); d2=np.array([res[k]['clip'][0]-res[k]['none'][0] for k in keys])
        print('   |dv| bad vs none: max %.1f, median %.2f; clip vs none: max %.1f'%(np.abs(d).max(),np.median(np.abs(d)),np.abs(d2).max()))
        print('   template changed: bad %d, clip %d'%(sum(res[k]['bad'][2:]!=res[k]['none'][2:] for k in keys),sum(res[k]['clip'][2:]!=res[k]['none'][2:] for k in keys)))
    print('   pixels masked: bad median %d; clip median %d'%(np.median([res[k]['nbad'] for k in keys]),np.median([res[k]['nclip'] for k in keys])))
