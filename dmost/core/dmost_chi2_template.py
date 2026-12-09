#!/usr/bin/env python

import numpy as np
import os

import matplotlib.pyplot as plt
import matplotlib.backends.backend_pdf
from matplotlib import ticker

from astropy.table import Table
from astropy.io import fits
import glob
import time

from scipy.optimize import curve_fit
import scipy.ndimage as scipynd

from dmost import dmost_utils
from dmost.core import dmost_template_color
DEIMOS_RAW     = os.getenv('DEIMOS_RAW')


#######################################################
# Create masks for chi2 evaluation and continuum fitting
# 
def create_chi2_masks(data_wave):
    
    
    # DETERMINE CHI2 NEAR STRONG LINES
    cmask1 = (data_wave > 6200) & (data_wave < 6750) 
    cmask2 = (data_wave > 6950) & (data_wave < 7140) 
    cmask3 = (data_wave > 7350) & (data_wave < 7550) 
    cmask4 = (data_wave > 7800) & (data_wave < 8125) 
    cmask5 = (data_wave > 8170) & (data_wave < 8210) 
    cmask6 = (data_wave > 8350) & (data_wave < 8875) 
    chi2_mask = cmask1 | cmask2 | cmask3 | cmask4 | cmask5 | cmask6


    # USE THIS FOR CONTINUUM FITTING
     # EXCLUDE FOR CONTINUUM FITTING
    cmask1 = (data_wave > 6554) & (data_wave < 6567) 
    cmask2 = (data_wave > 6855) & (data_wave < 6912)
    cmask3 = (data_wave > 7167) & (data_wave < 7320)
    cmask4 = (data_wave > 7590) & (data_wave < 7680) 
    cmask5 = (data_wave > 8160) & (data_wave < 8300)
    cmask6 = (data_wave > 8970) & (data_wave < 9030)

    
    cmaski = cmask1 | cmask2 | cmask3 | cmask4 | cmask5 | cmask6
    continuum_mask = np.invert(cmaski)


    return continuum_mask, chi2_mask


########################################
def fit_continuum(data_wave,data_flux,data_ivar,cmask,synth_flux,npoly):

    # FIT CONTINUUM -- for weights use 1/sigma
    m=(data_flux > np.percentile(data_flux,3)) & (data_flux < np.percentile(data_flux,99.5))

    
    ivar = data_ivar
    p    = np.polyfit(data_wave[cmask&m],data_flux[cmask&m]/synth_flux[cmask&m],npoly,w=np.sqrt(ivar[cmask&m]))

    
    # ADD CONTNUMM TO SYNTHETIC SPECTRUM
    model_flux = synth_flux * faster_polyval(p, data_wave)

    
    return p, model_flux


########################################
def fit_syn_continuum_telluric(data_wave,data_flux,data_ivar,cmask,synth_flux):

    
    # FIT CONTINUUM -- for weights use 1/sigma
    ivar = data_ivar/synth_flux**2
    p = np.polyfit(data_wave[cmask],data_flux[cmask]/synth_flux[cmask],5,w=np.sqrt(ivar[cmask]))
    fit=np.poly1d(p)
   
    d = data_flux/fit(data_wave)
    cmask2 = (d > np.percentile(d,15)) & (d < np.percentile(d,99))
    p = np.polyfit(data_wave[cmask2],data_flux[cmask2]/synth_flux[cmask2],5,w=np.sqrt(ivar[cmask2]))

    # ADD CONTNUMM TO SYNTHETIC SPECTRUM
    continuum_syn_flux = synth_flux * faster_polyval(p, data_wave)

    return continuum_syn_flux

###############################################
def calc_chi2(data_flux,data_wave,data_ivar,final_fit,nparam=3):

    chi2 = np.sum((data_flux - final_fit)**2 * data_ivar)/(np.size(data_flux)-nparam)
    return chi2


###############################################
def single_stellar_template(file,data_wave,data_flux,data_ivar,losvd_pix,vbest,npoly,tflux=1.0):

    # LINEAR 0.02 A TEMPLATE GRID (velocity review B12a); tflux = SMOOTHED
    # TELLURIC MODEL ON data_wave (B12b)
    pwave, phx_flux, teff, logg, feh = dmost_utils.read_template_linear(file)

    # CREATE MODEL
    conv_spec = scipynd.gaussian_filter1d(phx_flux,losvd_pix,truncate=3)

    # MASK TELLURIC REGIONS
    cmask, chi2_mask = create_chi2_masks(data_wave)

    # Velocity shift star
    conv_int_flux   = np.interp(data_wave,pwave*np.exp(vbest/2.997924e5),conv_spec) * tflux


    # FIT CONTINUUM
    p, final_model = fit_continuum(data_wave,data_flux,data_ivar,cmask,conv_int_flux,npoly)

    return final_model


########################################
def faster_polyval(p, x):
    y = np.zeros(x.shape, dtype=float)
    for i, v in enumerate(p):
        y *= x
        y += v
    return y

###############################################
def chi2_single_stellar_template(phx_flux,pwave,data_wave,data_flux,data_ivar,losvd_pix,vrange,\
                                 cmask,chi2_mask,npoly,tflux=1.0):
    '''
    Best velocity and reduced chi2 for one template.
    pwave/phx_flux: template on the linear 0.02 A grid (B12a), so losvd_pix =
    sigma_A / 0.02 is exact. tflux: smoothed telluric model on data_wave (B12b).
    '''

    # CREATE MODEL
    conv_spec = scipynd.gaussian_filter1d(phx_flux,losvd_pix,truncate=3)

    def model_at(v):
        return np.interp(data_wave, pwave*np.exp(v/2.997924e5), conv_spec) * tflux

    def chi2_at(v, cont):
        final_fit_tmp = model_at(v) * cont
        return calc_chi2(data_flux[chi2_mask],data_wave[chi2_mask],\
                         data_ivar[chi2_mask], final_fit_tmp[chi2_mask])

    # COARSE SCAN: CONTINUUM FITTED ONCE AT v = 0, FOR SPEED
    cont_p, tmp = fit_continuum(data_wave,data_flux,data_ivar,cmask,model_at(0.),npoly)
    cont        = faster_polyval(cont_p,data_wave)
    vchi2       = np.array([chi2_at(v, cont) for v in vrange])
    v0          = vrange[np.argmin(vchi2)]

    # REFINE (velocity review B12c): REFIT THE CONTINUUM AT THE COARSE MINIMUM
    # (AT v = 0 THE LINES OF A STAR AT -400 km/s ARE MISALIGNED), SCAN +/-15
    # km/s IN 2.5 km/s STEPS AND TAKE THE PARABOLIC MINIMUM, SO TEMPLATES ARE
    # COMPARED AT THEIR TRUE MINIMA, NOT THE 10 km/s GRID.
    cont_p, tmp = fit_continuum(data_wave,data_flux,data_ivar,cmask,model_at(v0),npoly)
    cont        = faster_polyval(cont_p,data_wave)
    vfine       = np.arange(v0-15., v0+15.1, 2.5)
    cfine       = np.array([chi2_at(v, cont) for v in vfine])
    k           = int(np.clip(np.argmin(cfine), 1, np.size(vfine)-2))
    pa, pb, pc  = np.polyfit(vfine[k-1:k+2], cfine[k-1:k+2], 2)

    min_v, min_chi2 = vfine[np.argmin(cfine)], np.min(cfine)
    if pa > 0:
        vpar = np.clip(-pb/(2.*pa), vfine[k-1], vfine[k+1])
        min_v, min_chi2 = vpar, np.polyval([pa,pb,pc], vpar)

    return min_v,min_chi2


def projected_chi_plot(x,y,z):
    
    unq_a = np.unique(x)
    unq_b = np.unique(y)
    aa,bb,cc = [],[],[]
    
    
    for a in unq_a:
        for b in unq_b:
            m=(x == a) & (y == b)
            if np.sum(m) > 0:
                cc = np.append(cc,np.min(z[m]))
                aa = np.append(aa,a)
                bb = np.append(bb,b)

    return aa,bb,cc


###############################################
def get_stellar_template_files(SN):

    # FINEST GRID FOR EVERY STAR (velocity review B17, 2026-12-09: WAS grid2
    # AT 10 < SN < 25 AND grid3 AT SN <= 10; LOW-S/N STARS ARE NOW LIMITED IN
    # Teff BY THEIR PHOTOMETRIC COLOR INSTEAD, SEE dmost_template_color)
    grid = 'grid1'

    templ = DEIMOS_RAW + '/templates/pheonix/'+grid+'/dmost*'
    pfiles = glob.glob(templ)
    
    
    return pfiles, grid

###############################################
def chi2_best_template(f,data_wave,data_flux,data_ivar,losvd_pix,vrange,pdf,plot=1,tflux=1.0,teff_allowed=None):
    
    best_chi, best_v, best_t       = [], [], []
    best_feh, best_teff, best_logg = [], [], []

    
    # GRAB TEMPLATES FOR SPECIFIC SN
    phx_files, grid = get_stellar_template_files(f['collate1d_SN'])

    # COLOR-LIMITED Teff FOR LOW-S/N STARS (velocity review B17)
    if teff_allowed is not None:
        phx_files = [p for p in phx_files if dmost_template_color.template_teff_from_filename(p) in teff_allowed]
    
    cmask, chi2_mask = create_chi2_masks(data_wave)


    # CONTINUUM POLYNOMIAL SET BY SN LIMITS
    npoly = 5
    if (f['collate1d_SN']) > 100:
        npoly=7


    dmin = np.min(data_wave) - 20
    dmax = np.max(data_wave) + 20

    
           
        
    # LOOP THROUGH ALL TEMPLATES (READ ONCE PER PROCESS AND CACHED, B12d)
    for phx_file in phx_files:

        pwave, phx_flux, teff, logg, feh = dmost_utils.read_template_linear(phx_file)

        # TRIM WAVELENGTH OF TEMPLATES TO SPEED UP COMPUTATION
        mp = (pwave > dmin) & (pwave<dmax)

        # RUN ONE STELLAR TEMPLATE
        min_v,min_chi2 = chi2_single_stellar_template(phx_flux[mp],pwave[mp],data_wave,data_flux,\
                                           data_ivar,losvd_pix,vrange,cmask,chi2_mask,npoly,tflux=tflux)

        if min_chi2 > 0.1:
            best_chi = np.append(best_chi,min_chi2)
            best_v   = np.append(best_v,min_v)
            best_t   = np.append(best_t,phx_file)
            best_feh = np.append(best_feh,feh)
            best_logg= np.append(best_logg,logg)
            best_teff= np.append(best_teff,teff)

    # BEST TEMPLATE, CHOSEN ONCE AFTER THE LOOP (velocity review B12e: final_file
    # WAS RESET INSIDE THE LOOP, SO IT WAS '' IF THE LAST TEMPLATE FAILED)
    final_file = ''
    if np.size(best_chi) == 0:
        return final_file, f, pdf

    n          = np.argmin(best_chi)
    final_file = best_t[n]
    tfile      = final_file.split('pheonix/')

    f['chi2_tfile'] = tfile[1]
    f['chi2_tgrid'] = grid
    f['chi2_tchi2'] = best_chi[n]
    f['chi2_v']     = best_v[n]
    f['chi2_teff']  = best_teff[n]
    f['chi2_logg']  = best_logg[n]
    f['chi2_feh']   = best_feh[n]


    # PLOT RESULTS
    if (plot==1):
        vmn = np.log(np.min(best_chi))
        tmp = np.percentile(best_chi,25)
        if vmn <=0:
            tmp=1.
            vmn = 0
        vmx = np.log(vmn + tmp)

        
        fig, (ax1, ax2,ax3) = plt.subplots(1, 3,figsize=(20,5))
        plt.rcParams.update({'font.size': 14})

        aa,bb,cc = projected_chi_plot(best_teff,best_feh,best_chi)
        ax1.scatter(aa,bb,c=np.log(cc),vmin=vmn,vmax=vmx,cmap='cool')
        ax1.plot(best_teff[n],best_feh[n],'o',mfc='none',mec='k',ms=15)
        ax1.set_xlabel('Teff')
        ax1.set_ylabel('[Fe/H]')
        ax1.set_title('Teff = {:0.1f}'.format(f['chi2_teff']))
        ax1.set_xlim(2400,8100)
        ax1.set_ylim(-4.2,0.2)

        aa,bb,cc = projected_chi_plot(best_teff,best_logg,best_chi)
        ax2.scatter(aa,bb,c=np.log(cc),vmin=vmn,vmax=vmx,cmap='cool')
        ax2.plot(best_teff[n],best_logg[n],'o',mfc='none',mec='k',ms=15)
        ax2.set_xlabel('Teff')
        ax2.set_ylabel('Logg')
        ax2.set_title('Logg = {:0.1f}'.format(f['chi2_logg']))
        ax2.set_xlim(2400,8100)
        ax2.set_ylim(0.5,5.5)

        
        aa,bb,cc = projected_chi_plot(best_feh,best_logg,best_chi)
        ax3.scatter(aa,bb,c=np.log(cc),vmin=vmn,vmax=vmx,cmap='cool')
        ax3.plot(best_feh[n],best_logg[n],'o',mfc='none',mec='k',ms=15)
        ax3.set_xlabel('[Fe/H]')
        ax3.set_ylabel('Logg')
        ax3.set_title('[Fe/H] = {:0.1f}'.format(f['chi2_feh']))
        ax3.set_ylim(-4.2,0.2)
        ax3.set_ylim(0.5,5.5)

        
        # MAKE COLORBAR
        v1 = np.linspace(vmn,vmx, 8, endpoint=True)
        cax, _    = matplotlib.colorbar.make_axes(ax3,ticks=v1)
        normalize = matplotlib.colors.Normalize(vmin = vmn,vmax=vmx)
        cbar      = matplotlib.colorbar.ColorbarBase(cax,norm=normalize,cmap=matplotlib.cm.cool)

        positions = v1
        labels = ['{:0.1f}'.format(np.exp(i)) for i in v1]
        cbar.ax.yaxis.set_major_locator(ticker.FixedLocator(positions))
        cbar.ax.yaxis.set_major_formatter(ticker.FixedFormatter(labels))
        cbar.ax.set_ylabel('chi2')

        pdf.savefig()
        plt.close(fig)
        

        
        fig,ax = plt.subplots(figsize=(20,5))
        plt.rcParams.update({'font.size': 14})

        # PIXELS EXCLUDED FROM THE FIT (data_ivar = 0, INCLUDING THE B12g
        # BAD-PIXEL MASK) ARE LEFT OUT OF THE LINE AND MARKED IN RED
        good = dmost_utils.plot_qa_spectrum(ax,data_wave,data_flux,data_ivar,color='k',label='full spectrum')
        ax.plot(data_wave,np.where(chi2_mask & good,data_flux,np.nan),'grey',label='fitted region',linewidth=0.8)
        model = single_stellar_template(final_file,data_wave,data_flux,data_ivar,losvd_pix,f['chi2_v'],npoly,tflux=tflux)
        plt.plot(data_wave,model,'r',label='Model',linewidth=0.8,alpha=0.8)
        plt.title('{}    SN = {:0.1f}   chi2 = {:0.1f}   v = {:0.1f}'.format(f['objname'],f['collate1d_SN'],f['chi2_tchi2'],f['chi2_v']))
        plt.legend(loc=1,fontsize=12,title='{}  xpos={}\n fwhm = {:0.2f}'.format(f['det'][0],int(f['spat_pixpos'][0]),\
                                               np.median(f['opt_fwhm'])))

        pdf.savefig()
        plt.close(fig)

    return final_file, f, pdf




###############################################
###############################################
def clear_slit_fits(slits, ii):
    '''Clear template and velocity results of a flagged slit, so no stale
    velocity from an earlier run survives (velocity review N1, B12h).'''
    slits['chi2_tfile'][ii], slits['chi2_tgrid'][ii] = '', ''
    for col in ['chi2_tchi2','chi2_v','chi2_teff','chi2_logg','chi2_feh']:
        slits[col][ii] = -1
    slits['emcee_good'][ii] = 0
    slits['coadd_good'][ii] = 0


######################################################
def run_chi2_templates(data_dir, slits, mask, clobber=0):
    

    # QA FILENAME
    file  = data_dir+'QA/chi2_collate1d_'+mask['maskname'][0]+'.pdf'
    pdf   = matplotlib.backends.backend_pdf.PdfPages(file)
    
    SNmin =1.5

    # BROADCAST
    logfile      = data_dir + mask['maskname'][0]+'_dmost.log'
    log          = open(logfile,'a')   

    m = (slits['marz_flag'] < 3) & (slits['collate1d_SN'] > SNmin) 
    dmost_utils.printlog(log,'{} Finding chi2 templates for {} stellar slits w/SN > {}'.format(mask['maskname'][0],np.sum(m), SNmin))
     
    # V RANGE FOR TEMPLATE FINDER
    # OBSERVED-FRAME VELOCITY GRID, +/-800 km/s TO MATCH THE emcee v PRIOR
    # (2026-12-08, velocity review B11: WAS arange(-500,500,10), WHICH PINNED
    # chi2_v FOR 796 STARS, MOSTLY M31/M32 FIELDS, AND PICKED THEIR TEMPLATE
    # AT THE WRONG VELOCITY)
    vrange = np.arange(-800,801,10)
    nexp = mask['nexp'][0]

    # PHOTOMETRIC COLORS FOR THE Teff LIMIT AT LOW S/N (velocity review B17)
    for col,fill in [('chi2_color',-999.),('chi2_color_type','  '),('chi2_teff_min',-1.),('chi2_teff_max',-1.),('flag_neg_flux',0),('flag_badpix',0)]:
        if col not in slits.colnames:
            slits[col] = np.full(len(slits),fill)
    color, ctype = dmost_template_color.match_slit_colors(slits)
    grid1_teffs  = [dmost_template_color.template_teff_from_filename(p) for p in get_stellar_template_files(100.)[0]]
    dmost_utils.printlog(log,'{} Colors for {} of {} slits ({} g-r, {} g-i; {} more with g-r, g-i disagreeing: no limit) from {}'.format(mask['maskname'][0],
                         np.sum((ctype=='gr')|(ctype=='gi')),len(slits),np.sum(ctype=='gr'),np.sum(ctype=='gi'),np.sum(ctype=='xx'),dmost_template_color.phot_catalog_dir()))

    # TELLURIC MODEL FOR THE COADD (velocity review B12b): THE FIRST EXPOSURE'S
    # FIT, AS IN dmost_coadd_emcee, SO TEMPLATE SELECTION USES THE SAME
    # star x telluric MODEL AS THE VELOCITY FITS
    tfile    = glob.glob(data_dir+'/dmost/telluric_'+mask['maskname'][0]+'_'+mask['fname'][0]+'*.fits')
    telluric = Table.read(tfile[0]) if np.size(tfile) > 0 else None
    if telluric is None:
        dmost_utils.printlog(log,'{} No telluric file: templates fitted without tellurics'.format(mask['maskname'][0]))

    nneg, nbad = 0, 0
    for ii,obj in enumerate(slits): 

        # RE-EVALUATED BELOW (velocity review N1)
        slits['flag_neg_flux'][ii] = 0
        slits['flag_badpix'][ii]   = 0

        # FIND TEMPLATES FOR GOOD NON-GALAXY SLITS
        is_good_slit = dmost_utils.is_good_slit(obj,remove_galaxies=1)
        if (is_good_slit) & (obj['collate1d_SN'] > SNmin):

            jhdu = fits.open(data_dir+'collate1d_flex/'+obj['collate1d_filename'])

            jwave,jflux,jivar, SN = dmost_utils.load_coadd_collate1d(obj,jhdu) 
            vexp = 0
            #if (obj['skip_flag'][0] == 0):
            #    m=obj['skip_flag'] != 0 
            #    vexp=m[0]
            wave_lims = dmost_utils.vignetting_limits(obj,vexp,jwave)

            data_wave = jwave[wave_lims]
            data_flux = jflux[wave_lims]
            data_ivar = jivar[wave_lims]

            # CORRECT CHIP GAP
            fcorr = obj['chip_gap_corr_collate1d']
            bwave_gap = np.median(obj['chip_gap_b'])
            data_flux,data_ivar = dmost_utils.correct_chip_gap(fcorr,bwave_gap,data_wave,data_flux,data_ivar)

            # SLITS WITH NEGATIVE MEDIAN FLUX IN THE FIT WINDOWS ARE OVER-SUBTRACTED
            # SKY (OFTEN A NEIGHBOR'S INVERTED SPECTRUM), NOT THE TARGET: FLAG AND
            # SKIP (velocity review N1; serendips and targets, user 2026-12-09).
            # CHECKED BEFORE THE BAD-PIXEL MASK, WHICH REMOVES MOST PIXELS OF A
            # STRONGLY NEGATIVE SPECTRUM AND WOULD HIDE IT
            cm = create_chi2_masks(data_wave)[1] & (data_ivar > 0)
            if (np.sum(cm) > 100) and (np.median(data_flux[cm]) <= 0):
                slits['flag_neg_flux'][ii] = 1
                nneg += 1
                clear_slit_fits(slits, ii)
                continue

            # SLITS WITH > 5% OF PIXELS MASKED AS BAD HAVE NOISE FAR ABOVE THEIR
            # STATED ERRORS (SPURIOUS SERENDIPS, BROKEN EXTRACTIONS): FLAG AND
            # SKIP (velocity review B12h)
            if dmost_utils.bad_pixel_fraction(data_flux,data_ivar) > dmost_utils.BADPIX_FLAG_FRAC:
                slits['flag_badpix'][ii] = 1
                nbad += 1
                clear_slit_fits(slits, ii)
                continue

            # MASK PIXELS THAT CANNOT BE STELLAR (velocity review B12g)
            data_ivar = dmost_utils.mask_bad_pixels(data_flux,data_ivar)

            # LSF
            losvd_pix = np.mean(obj['fit_lsf_corr'][obj['fit_lsf_corr']>0])/ 0.02


            tflux = 1.0
            if telluric is not None:
                sm_tell = scipynd.gaussian_filter1d(telluric['flux'],losvd_pix,truncate=3)
                tflux   = np.interp(data_wave,telluric['wave'],sm_tell)

            # Teff WINDOW FROM COLOR AT LOW S/N; NO LIMIT WITHOUT A COLOR (B17)
            teff_allowed = None
            slits['chi2_color'][ii]      = color[ii] if np.isfinite(color[ii]) else -999.
            slits['chi2_color_type'][ii] = ctype[ii]
            slits['chi2_teff_min'][ii]   = -1.
            slits['chi2_teff_max'][ii]   = -1.
            if (obj['collate1d_SN'] <= dmost_template_color.TEMPLATE_COLOR_SN_MAX) & (ctype[ii] in dmost_template_color.COLOR_TEFF):
                tpred, tsig  = dmost_template_color.predicted_teff(color[ii],ctype[ii])
                teff_allowed = dmost_template_color.allowed_teffs(tpred,tsig,grid1_teffs)
                slits['chi2_teff_min'][ii] = np.min(teff_allowed)
                slits['chi2_teff_max'][ii] = np.max(teff_allowed)

            best_file,f,pdf = chi2_best_template(obj,data_wave,data_flux,data_ivar,losvd_pix,vrange,pdf,plot=1,tflux=tflux,teff_allowed=teff_allowed)

            slits['chi2_tfile'][ii] = f['chi2_tfile']
            slits['chi2_tgrid'][ii] = f['chi2_tgrid']
            slits['chi2_tchi2'][ii] = f['chi2_tchi2']
            slits['chi2_v'][ii]     = f['chi2_v']
            slits['chi2_teff'][ii]  = f['chi2_teff']
            slits['chi2_logg'][ii]  = f['chi2_logg']
            slits['chi2_feh'][ii]   = f['chi2_feh']

    if nneg > 0:
        dmost_utils.printlog(log,'{} Skipped {} slits with negative median flux'.format(mask['maskname'][0],nneg))
    if nbad > 0:
        dmost_utils.printlog(log,'{} Skipped {} slits with > {:.0f}% bad pixels'.format(mask['maskname'][0],nbad,100*dmost_utils.BADPIX_FLAG_FRAC))
    pdf.close()
    log.close()

    mask['flag_template'][:] = 1
    return slits, mask



