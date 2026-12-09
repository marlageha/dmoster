import numpy as np, scipy.ndimage as nd
def bad_pixels(f, iv, nneg=5., npos=10., frac=0.2, width=101, pct=90):
    f=np.asarray(f,float); sig=np.sqrt(np.clip(np.asarray(iv,float),0,None))
    ref=nd.percentile_filter(f,pct,width,mode='nearest')
    neg = f*sig < -nneg
    pos = ((f-ref)*sig > npos) & (f > (1+frac)*np.abs(ref))
    return neg|pos
