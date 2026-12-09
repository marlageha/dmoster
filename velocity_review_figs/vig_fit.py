import pickle, json, numpy as np
R=[r for r in pickle.load(open('vig_rows.pkl','rb')) if np.isfinite(r['b0.8']) and np.isfinite(r['r0.8']) and 2300<r['wmax']-r['wmin']<2900]
fit={}
for d in ['MSC01','MSC04']:
    s=[r for r in R if r['det']==d]; x=np.array([r['xpos'] for r in s])
    for side,k in [('blue','b0.8'),('red','r0.8')]:
        y=np.array([(r[k]-r['wmin']) if side=='blue' else (r['wmax']-r[k]) for r in s])
        xb,yb,nb=[],[],[]
        for a in range(0,2100,100):
            q=(x>=a)&(x<a+100)
            if q.sum()>=8: xb.append(a+50); yb.append(np.median(y[q])); nb.append(q.sum())
        xb,yb=np.array(xb),np.array(yb)
        # vignetted range: bins with median > 20 A; fit quadratic there, zero outside
        v=yb>20
        if d=='MSC01': xs=xb[v&(xb<1400)]; ys=yb[v&(xb<1400)]
        else: xs=xb[v&(xb>600)]; ys=yb[v&(xb>600)]
        c=np.polyfit(xs,ys,2,w=np.sqrt(np.array(nb)[np.isin(xb,xs)]))
        # zero crossing defines where vignetting starts
        xx=np.arange(0,2100); yy=np.clip(np.polyval(c,xx),0,None)
        if d=='MSC01': z=xx[np.argmax(yy<=0)] if np.any(yy<=0) else 2100
        else: z=xx[np.where(yy<=0)[0].max()+1] if np.any(yy<=0) else 0
        fit[f'{d}_{side}']=dict(coef=list(c),zero=int(z))
        print(f'{d} {side}: quadratic {np.round(c,6)}  (bins used {len(xs)}); trim at xpos 0/500/1000/1500/2000: {[int(max(0,np.polyval(c,p))) if ((d=="MSC01" and p<z) or (d=="MSC04" and p>z)) else 0 for p in (0,500,1000,1500,2000)]}; zero at xpos {z}')
json.dump(fit,open('vig_fit.json','w'))
