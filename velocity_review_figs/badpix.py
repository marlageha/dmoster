import numpy as np, scipy.ndimage as nd
def bad_pixels(f, iv, nneg=5., npos=10., frac=0.2, width=101):
    f=np.asarray(f,float); iv=np.clip(np.asarray(iv,float),0,None); sig=np.sqrt(iv)
    med=nd.median_filter(f,width,mode='nearest')
    neg = f*sig < -nneg
    pos = ((f-med)*sig > npos) & (f > (1+frac)*np.abs(med))
    return neg|pos
