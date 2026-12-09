import sys, os, glob, numpy as np, copy
os.environ.setdefault('DEIMOS_RAW','/Users/marla.geha/Dropbox/DEIMOS/')
sys.path.insert(0,'/Users/marla.geha/claude-projects/dmoster'); sys.path.insert(0,'/Users/marla.geha/claude-projects')
from astropy.io import fits
from astropy.table import Table
import scipy.ndimage as nd, matplotlib.backends.backend_pdf
from dmost import dmost_utils
from dmost.core import dmost_chi2_template as ct
mk=sys.argv[1]; k0=int(sys.argv[2]); step=int(sys.argv[3]); nmax=int(sys.argv[4])
D=f'/Users/marla.geha/data_pypeit_v1.9/{mk}/'
slits,mask=dmost_utils.read_dmost(D+f'dmost/dmost_{mk}.fits')
tel=Table.read(glob.glob(D+'dmost/telluric_'+mask['maskname'][0]+'_'+mask['fname'][0]+'*.fits')[0])
pdf=matplotlib.backends.backend_pdf.PdfPages(f'b12f_logg_{mk}_{k0}.pdf')
V=np.arange(-800,801,10)
st=[i for i in range(len(slits)) if dmost_utils.is_good_slit(slits[i],remove_galaxies=1) and slits['collate1d_SN'][i]>15 and slits['dmost_v_err'][i]>0]
st=sorted(st,key=lambda i:-slits['collate1d_SN'][i])[k0::step][:nmax]
for i in st:
    res=[]
    for flex in [1,0]:
        o=copy.deepcopy(slits[i]) if False else slits[i:i+1].copy()[0]
        h=fits.open(D+'collate1d_flex/'+o['collate1d_filename'])
        w,f,iv,SN=dmost_utils.load_coadd_collate1d(o,h,flexure=flex); L=dmost_utils.vignetting_limits(o,0,w); w,f,iv=w[L],f[L],iv[L]
        f,iv=dmost_utils.correct_chip_gap(o['chip_gap_corr_collate1d'],np.median(o['chip_gap_b']),w,f,iv)
        lp=np.mean(o['fit_lsf_corr'][o['fit_lsf_corr']>0])/0.02
        tf=np.interp(w,tel['wave'],nd.gaussian_filter1d(tel['flux'],lp,truncate=3))
        ff,fo,pdf=ct.chi2_best_template(o,w,f,iv,lp,V,pdf,plot=0,tflux=tf)
        res.append((fo['chi2_v'],fo['chi2_teff'],fo['chi2_logg'],fo['chi2_feh'],fo['chi2_tchi2']))
    vf=slits['dmost_v'][i]-np.mean(mask['vhelio'])+0.1
    print(f"{mk} {str(slits['objname'][i])[:16]:16s} S/N {slits['collate1d_SN'][i]:6.1f} | double flexure: dv {res[0][0]-vf:6.1f} T{res[0][1]:.0f} g{res[0][2]:.1f} {res[0][3]:+.1f} chi2 {res[0][4]:6.2f} | fixed: dv {res[1][0]-vf:6.1f} T{res[1][1]:.0f} g{res[1][2]:.1f} {res[1][3]:+.1f} chi2 {res[1][4]:6.2f}", flush=True)
pdf.close()
