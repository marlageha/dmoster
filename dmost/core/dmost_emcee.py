#!/usr/bin/env python

import numpy as np
import os,sys
import time
from types import SimpleNamespace
    
import matplotlib.pyplot as plt
import matplotlib.backends.backend_pdf

from astropy.table import Table
from astropy import units as u
from astropy.io import ascii,fits


import emcee, corner
import glob
import h5py

from dmost import dmost_utils

import scipy.ndimage as scipynd
from scipy.optimize import curve_fit
from scipy.stats import kurtosis, skew


DEIMOS_RAW     = os.getenv('DEIMOS_RAW')
DEIMOS_REDUX   = os.getenv('DEIMOS_REDUX')

from numpy.core.multiarray import interp as compiled_interp



###################################################
def mk_single_model(theta, wave, flux, ivar, twave,tflux, pflux,pwave, npoly, pfit):

    # EVALUATED DIRECTLY AT THE DATA WAVELENGTHS (velocity review S1):
    #   model(lam) = T(lam - d) * P((lam - d) exp(-v/c)) * C(lam),  d = 0.02 w
    # MATHEMATICALLY THE SAME AS THE OLD VERSION (STAR SHIFTED ON THE TELLURIC
    # GRID, PRODUCT SHIFTED BY d, RESAMPLED TO THE DATA), ONE INTERPOLATION
    # FEWER. twave/pwave ARE THE 0.05 A GRIDS FROM dmost_utils.resample_model.
    lam   = wave - theta[1]*0.02
    model = compiled_interp(lam, twave, tflux) * \
            compiled_interp(lam*np.exp(-theta[0]/2.997924e5), pwave, pflux) * \
            faster_polyval(pfit, wave)

    return model


def shift_v(pwave,v):
    swave = pwave * np.e**(v/2.997924e5)
    return swave


def faster_polyval(p, x):
    y = np.zeros(x.shape, dtype=float)
    for i, v in enumerate(p):
        y *= x
        y += v
    return y


############################
def get_poly_fit(theta, wave, flux, ivar, twave,tflux, pflux,pwave, npoly):

    # STELLAR x TELLURIC MODEL AT THE DATA WAVELENGTHS (velocity review S1)
    lam           = wave - theta[1]*0.02
    conv_int_spec = np.interp(lam, twave, tflux) * np.interp(lam*np.exp(-theta[0]/2.997924e5), pwave, pflux)


    # FIT CONTINUUM
    m  = (flux > np.percentile(flux,5)) & (flux < np.percentile(flux,99.9))
    # np.polyfit SQUARES ITS WEIGHTS, SO PASS 1/sigma = sqrt(ivar), AS IN
    # dmost_coadd_emcee (2026-12-08, velocity review B3: was w=ivar, i.e.
    # 1/sigma^4 weighting; effect on v ~1-2% of the velocity error)
    p  = np.polyfit(wave[m],flux[m]/conv_int_spec[m],npoly,w=np.sqrt(ivar[m]))

       
    return p



######################################################
def lnprob_v(theta, wave, flux, ivar, twave,tflux, pflux,pwave,npoly,pfit):
 
    lp = lnprior_v(theta)

    if not np.isfinite(lp):
        return -np.inf

    return lp + lnlike_v(theta, wave, flux, ivar, twave,tflux, pflux,pwave,npoly,pfit)


######################################################
def lnprior_v(theta):
   
    #v = theta[0],  w = theta[1]
    if (-800. < theta[0] < 800.) & (-40. < theta[1] < 40.):
        return 0.0
    
    return -np.inf

######################################################
def lnlike_v(theta, wave, flux, ivar, twave,tflux, pflux,pwave,npoly, pfit):

    # MAKE MODEL
    model = mk_single_model(theta, wave, flux, ivar, twave, tflux, pflux,pwave,npoly,pfit)

    chi2 = ((flux - model)**2)*(ivar)
    lnl  = -0.5 * np.sum(chi2)
    
    return lnl


######################################################
# INITIALIZE WALKERS
def initialize_walkers(vguess,wguess,rng=None):

    # v, w.  rng: SEEDED np.random.RandomState (velocity review B8c)
    if rng is None:
        rng = np.random.RandomState()
    ndim, nwalkers = 2, 20
    p0 =  rng.rand(ndim * nwalkers).reshape((nwalkers, ndim))

    # v 
    p0[:,0] = (p0[:,0]*50. - 25.) + vguess
    
    # W SHIFT
    p0[:,1] = (p0[:,1] * 10 - 5) + wguess
    
    return ndim,nwalkers,p0



######################################################
def read_best_template(pfile):
    # LINEAR 0.02 A GRID, SO losvd_pix = fit_lsf/0.02 IS EXACT (velocity review B12a)
    pfile    = DEIMOS_RAW + '/templates/pheonix/'+pfile
    pwave, pflux, teff, logg, feh = dmost_utils.read_template_linear(pfile)

    return pwave, pflux

######################################################
def mk_emcee_plots(pdf, slits, nexp, arg, sampler, wave, flux, model, mask, ivar=None):

    
    fig, (ax1, ax2) = plt.subplots(1, 2,figsize=(20,5))

    burnin = slits['emcee_burnin'][arg,nexp]

    for ii in range(20):
        ax1.plot(sampler.chain[ii,:,0]+mask['vhelio'][nexp], color="k",linewidth=0.5,alpha=0.8)

    ks = 'S={:0.2f}\nK={:0.2f}'.format(slits['emcee_skew'][arg,nexp],slits['emcee_kertosis'][arg,nexp])
    ax1.text(0.89,0.05,ks,transform=ax1.transAxes, bbox=dict(facecolor='none', edgecolor='grey', pad=3))

    verr = slits['emcee_v_err84'][arg,nexp] - slits['emcee_v_err16'][arg,nexp]
    ax1.set_title('f_acc = {:0.3f}  err = {:0.2f} v = {:0.2f}'.format(np.mean(sampler.acceptance_fraction),verr,slits['emcee_v'][arg,nexp]))
    ax1.axvline(burnin)

    for ii in range(20):
        ax2.plot(sampler.chain[ii,:,1], color="k",linewidth=0.5,alpha=0.8)
    ax2.set_title('w = {:0.2f}  converge = {}'.format(slits['emcee_w'][arg,nexp],slits['emcee_converge'][arg,nexp]))
    ax2.axvline(burnin)

    pdf.savefig()
    plt.close(fig)


    # PLOT SPECTRUM
    fig, ax = plt.subplots(figsize=(20,5))
    if ivar is None:
        m = (flux > np.percentile(flux,0.1)) & (flux < np.percentile(flux,99.9))
        plt.plot(wave[m],flux[m],'k',linewidth=0.8)
    else:
        # PIXELS EXCLUDED FROM THE FIT (ivar = 0, INCLUDING THE B12g MASK) MARKED IN RED
        dmost_utils.plot_qa_spectrum(ax,wave,flux,ivar,color='k',label='spectrum',lw=0.8)
    plt.plot(wave,model,'r',linewidth=0.8,alpha=0.8,label='model')
    plt.title('{}   SN = {:0.1f}   chi2 = {:0.1f}'.format(slits['objname'][arg],slits['SN'][arg,nexp],\
                                                  slits['emcee_lnprob'][arg,nexp]))
    plt.legend(title='det={}  xpos={}\n chip gap = {:0.2f}'.format(slits['det'][arg,nexp],\
                         int(slits['spat_pixpos'][arg,nexp]),slits['chip_gap_corr_collate1d'][arg]),loc=1)


    pdf.savefig()
    plt.close(fig)

    # PLOT CORNER
    labels=['v','w']
    ndim=2

    samples   = sampler.chain[:, burnin:, :].reshape((-1, ndim)) 
    samples[:,0]  = samples[:,0] + mask['vhelio'][nexp] - dmost_utils.VELOCITY_ZP
    fig = corner.corner(samples, labels=labels,show_titles=True,quantiles=[0.158, 0.5, 0.840])

    pdf.savefig()
    plt.close('all')


    return pdf

######################################################
def run_sampler(sampler, p0, max_n):

    # POOL
    #with Pool() as pool:
    #sampler = sampler.sample(p0, iterations=max_n,progress = True)
    pos, prob, state = sampler.run_mcmc(p0, max_n,progress=False)
    
    try:
        tau    = sampler.get_autocorr_time(tol=0)
        burnin = int(2 * np.max(tau))
        converged = np.all(tau * 100 < sampler.iteration)
        print(tau,burnin, converged)
        convg = np.sum(converged)
    except:
        convg=0
        burnin=100
        
        
    return sampler, convg, burnin

######################################################
def test_emcee_exists(filename, fname):
    # 1 = NO STORED CHAIN FOR THIS EXPOSURE (RUN THE SAMPLER), 0 = CHAIN EXISTS.
    # FILE IS OPENED READ-ONLY AND CLOSED (velocity review B5: WAS LEFT OPEN)
    erun = 1
    if os.path.isfile(filename):
        with h5py.File(filename, 'r') as f:
            if fname in f.keys():
                erun = 0

    return erun

######################################################
def run_emcee_single(data_dir, slits, mask, nexp, arg, wave, flux, ivar,\
                     twave,sm_tell, sm_pflux,plogwave,npoly,pfit,clobber=0):

    # SET GUESSES AND INITIALIZE WALKERS
    # chi2_v IS MEASURED ON THE collate1d COADD IN THE OBSERVED FRAME (NO
    # vhelio APPLIED IN dmost_chi2_template), THE SAME FRAME THIS FIT RUNS IN.
    # (2026-12-08, velocity review B2: previously subtracted vhelio, starting
    # the walkers up to ~30 km/s off; no measurable effect on results.)
    vguess    = slits['chi2_v'][arg]
    wguess    = slits['telluric_w'][arg,nexp]
    if np.abs(wguess) > 40:
        wguess = 0
    # SEED FROM MASK/OBJECT/EXPOSURE SO RERUNS REPRODUCE (velocity review B8c)
    rng = np.random.RandomState(dmost_utils.emcee_seed(mask['maskname'][0], slits['objid'][arg], mask['fname'][nexp]))
    ndim, nwalkers,p0         = initialize_walkers(vguess,wguess,rng=rng)

    # BACKEND FILENAME
    filename = data_dir+'/emcee/'+mask['maskname'][0]+'_'+slits['objid'][arg]+'.h5'
    if slits['objname'][arg] == 'SERENDIP':
        filename = data_dir+'/emcee/'+mask['maskname'][0]+'_'+slits['objid'][arg]+'_SERENDIP'+str(slits['serendip'][arg])+'.h5'



    # SETUP BACKEND
    backend = emcee.backends.HDFBackend(filename,name = mask['fname'][nexp],read_only=False)

    # SET AND RUN SAMPLER
    erun = test_emcee_exists(filename, mask['fname'][nexp])
    
    # IF SAVED CHAIN DOESN'T EXIST, OR clobber IS SET, (RE)CREATE AND RUN.
    # (velocity review B5: clobber WAS ACCEPTED BUT NEVER USED, SO
    # rerun_emcee=1 SILENTLY REUSED THE STORED CHAINS)
    if (erun == 1) | (clobber == 1): 

        # PRE-RUN, NOT STORED, THEN REFIT THE CONTINUUM AT ITS MEDIAN (v,w)
        # (velocity review S2 and B4b: THE CONTINUUM WAS FIXED AT THE START GUESS)
        pre = emcee.EnsembleSampler(nwalkers, ndim, lnprob_v,\
                                  args=(wave, flux, ivar, twave,sm_tell,sm_pflux,plogwave,npoly,pfit))
        pre.random_state = rng.get_state()   # emcee's OWN MOVES, SAME SEED (B8c)
        pre.run_mcmc(p0, dmost_utils.EMCEE_PRERUN, progress=False)
        theta_pre = np.median(pre.get_chain()[dmost_utils.EMCEE_PRERUN//2:].reshape(-1,ndim),axis=0)
        try:
            pfit = get_poly_fit(theta_pre, wave, flux, ivar, twave,sm_tell,sm_pflux,plogwave,npoly)
        except Exception:
            pass

        # STORED CHAIN: CONTINUES FROM THE PRE-RUN, ADAPTIVE LENGTH (S2)
        backend.reset(nwalkers, ndim)
        sampler = emcee.EnsembleSampler(nwalkers, ndim, lnprob_v,\
                                  args=(wave, flux, ivar, twave,sm_tell,sm_pflux,plogwave,npoly,pfit),\
                                  backend=backend)#,pool=pool
        sampler.random_state = pre.random_state
        convg, tau = dmost_utils.run_emcee_chunks(sampler, pre.get_chain()[-1])

        
    # OR JUST READ IN PREVIOUS RESULTS
    else:
        print('Reading previous chains')
        sampler = emcee.EnsembleSampler(nwalkers, ndim, lnprob_v,\
                                  args=(wave, flux, ivar, twave,sm_tell,sm_pflux,plogwave,npoly,pfit),\
                                  backend=backend)
        tau   = dmost_utils.emcee_tau(sampler)
        convg = dmost_utils.emcee_converged(sampler, tau)
        # CONTINUUM AT THE STORED CHAIN'S MEDIAN, FOR THE BEST MODEL (S2)
        try:
            theta_med = np.median(sampler.get_chain()[sampler.iteration//2:].reshape(-1,ndim),axis=0)
            pfit = get_poly_fit(theta_med, wave, flux, ivar, twave,sm_tell,sm_pflux,plogwave,npoly)
        except Exception:
            pass

    # BURN-IN 2 tau, FLOOR 50 (WAS 75; THE PRE-RUN REMOVES THE TRANSIENT, S2)
    burnin = dmost_utils.emcee_burnin(tau)


    slits['emcee_converge'][arg,nexp] = convg
    slits['emcee_burnin'][arg,nexp]   = burnin


    theta = [np.mean(sampler.chain[:, burnin:, i])  for i in [0,1]]
    slits['emcee_f_acc'][arg,nexp]    = np.mean(sampler.acceptance_fraction)
    slits['emcee_nsamp'][arg,nexp]    = sampler.iteration


    zp = dmost_utils.VELOCITY_ZP   # Gaia/APOGEE ZERO POINT, DEFINED ONCE (velocity review B8a)
    
    for ii in [0,1]:
        mcmc = np.percentile(sampler.chain[:,burnin:, ii], [15.8, 50, 84.0])
        if (ii==0):
            slits['emcee_v'][arg,nexp]       = mcmc[1] +  mask['vhelio'][nexp] - zp
            slits['emcee_v_err16'][arg,nexp] = mcmc[0] +  mask['vhelio'][nexp] - zp
            slits['emcee_v_err84'][arg,nexp] = mcmc[2] +  mask['vhelio'][nexp] - zp
            slits['emcee_v_err'][arg,nexp]   = (slits['emcee_v_err84'][arg,nexp] - slits['emcee_v_err16'][arg,nexp])/2.
        if (ii==1):
            slits['emcee_w'][arg,nexp]       = mcmc[1]
            slits['emcee_w_err16'][arg,nexp] = mcmc[0]
            slits['emcee_w_err84'][arg,nexp] = mcmc[2]
            slits['emcee_w_err'][arg,nexp]   = (slits['emcee_w_err84'][arg,nexp] - slits['emcee_w_err16'][arg,nexp])/2.

    # CALCULATE SKEW/KERTOSIS
    chain  = np.array(sampler.chain[:,burnin:, 0]).flatten()
    slits['emcee_kertosis'][arg,nexp] = kurtosis(chain)
    slits['emcee_skew'][arg,nexp]     = skew(chain)


    # DETERMINE IF MCMC WAS SUCCESSFUL
    # SHAPE TEST ONLY FOR v_err >= 0.3 km/s (2026-12-08, velocity review B10)
    slits['emcee_good'][arg,nexp] = dmost_utils.emcee_is_good(slits['emcee_skew'][arg,nexp], slits['emcee_kertosis'][arg,nexp],
                                                              slits['emcee_f_acc'][arg,nexp], slits['emcee_v_err'][arg,nexp])

    # pfit: THE CONTINUUM ACTUALLY USED (REFIT AFTER THE PRE-RUN, S2)
    return sampler, slits, theta, pfit


######################################################

def fit_exposure_slit(job):
    '''
    emcee fit of one slit in one exposure (velocity review S4: the former
    body of the emcee_allslits loop, so it can run in a worker process).
    job = (data_dir, row, mask, nexp, wave, flux, ivar, telluric, clobber),
    with row a one-row copy of the slit table. Returns the updated row and
    what the QA plots need.
    '''
    data_dir, slits, mask, nexp, wave, flux, ivar, telluric, clobber = job
    arg = 0

    # MASK PIXELS THAT CANNOT BE STELLAR (velocity review B12g)
    ivar = dmost_utils.mask_bad_pixels(flux,ivar)


    # READ STELLAR TEMPLATE 
    plogwave,pflux = read_best_template(slits['chi2_tfile'][arg])


    # CONTINUUM POLYNOMIAL SET BY SN LIMITS
    npoly = 5
    if (slits['SN'][arg,nexp]) > 100:
        npoly=7


    # TRIM WAVELENGTH OF TEMPLATES TO SPEED UP COMPUTATION
    dmin = np.min(wave) - 20
    dmax = np.max(wave) + 20
    mt = (telluric['wave'] > dmin) & (telluric['wave']<dmax)
    # TEMPLATE NEEDS +/-800 km/s (~25 A AT 9300 A) BEYOND THE DATA (S1)
    mp = (plogwave > dmin-15) & (plogwave<dmax+15)


    # SMOOTH TEMPLATES 
    losvd_pix = slits['fit_lsf_corr'][arg,nexp]/ 0.02
    sm_pflux  = scipynd.gaussian_filter1d(pflux[mp],losvd_pix,truncate=3)
    pwave     = plogwave[mp]

    sm_tell   = scipynd.gaussian_filter1d(telluric['flux'][mt],losvd_pix,truncate=3)
    twave=telluric['wave'][mt]

    # RESAMPLE THE SMOOTHED MODELS TO 0.05 A FOR SPEED (velocity review S1)
    pwave, sm_pflux = dmost_utils.resample_model(pwave, sm_pflux)
    twave, sm_tell  = dmost_utils.resample_model(twave, sm_tell)


    vguess    = slits['chi2_v'][arg]
    wguess    = slits['telluric_w'][arg,nexp]
    if np.abs(wguess) > 40:
        wguess = 0

    print('SN = {:0.1f} det={}  xpos={}'.format(slits['SN'][arg,nexp],slits['det'][arg,0],int(slits['spat_pixpos'][arg,0])))

    try:
        pfit = get_poly_fit([vguess, wguess], wave, flux, ivar, twave,\
                                          sm_tell,sm_pflux,pwave, npoly)
    except:
        pfit = np.ones(npoly+1)


    # RUN EMCEE!!
    ###################
    t0 = time.time()
    sampler, slits, theta, pfit = run_emcee_single(data_dir, slits, mask, nexp, arg, wave, flux, ivar,\
                               twave,sm_tell, sm_pflux,pwave,npoly,pfit,clobber=clobber)
    t1=time.time()
    print('Time = {:0.5f}'.format(t1-t0))
    ###################




    # MAKE BEST MODEL 
    model = mk_single_model(theta, wave, flux, ivar, twave,sm_tell, \
                            sm_pflux,pwave, npoly,pfit)

    # SAVE QUALITY OF FIT INFO

    slits['emcee_lnprob'][arg,nexp]   = np.sum((flux - model)**2 * ivar)/(np.size(flux)-2)




    plot = dict(chain=sampler.chain, facc=sampler.acceptance_fraction,
                wave=wave, flux=flux, ivar=ivar, model=model)
    return slits, plot


def emcee_allslits(data_dir, slits, mask, nexp, hdu, telluric,SNmin,clobber=0,ncpu=1):
    
    # OPEN PDF QA FILE
    file  = data_dir+'QA/emcee_'+mask['maskname'][nexp]+'_'+mask['fname'][nexp]+'.pdf'
    pdf   = matplotlib.backends.backend_pdf.PdfPages(file)

    # TELLURIC AS PLAIN ARRAYS FOR THE WORKERS
    tell = {'wave':np.asarray(telluric['wave']), 'flux':np.asarray(telluric['flux'])}

    # READ THE DATA HERE (THE spec1d HDU STAYS IN THIS PROCESS), FIT IN
    # map_slits, SERIAL OR PARALLEL (velocity review S4)
    jobs, args = [], []
    for arg in np.arange(0,np.size(slits),1,dtype='int'):

        is_good_slit = dmost_utils.is_good_slit(slits[arg],nexp=nexp,remove_galaxies=1)

        if (slits['SN'][arg,nexp] > SNmin) & (is_good_slit):
            
            # READ DATA AND SET VIGNETTING LIMITS
            wave, flux, ivar, sky = dmost_utils.load_spectrum(slits[arg],nexp,hdu)
            wave_lims             = dmost_utils.vignetting_limits(slits[arg],nexp,wave)
            wave = wave[wave_lims]
            flux = flux[wave_lims]
            ivar = ivar[wave_lims]

            # CORRECT CHIP GAP
            flux,ivar = dmost_utils.correct_chip_gap(slits['chip_gap_corr'][arg,nexp],slits['chip_gap_b'][arg,nexp],wave,flux,ivar)

            jobs.append((data_dir, slits[arg:arg+1].copy(), mask, nexp, wave, flux, ivar, tell, clobber))
            args.append(arg)

    # COLLECT IN SLIT ORDER; QA PLOTS HERE, SO THE PDF IS THE SAME FOR ANY ncpu
    for arg, (row, plot) in zip(args, dmost_utils.map_slits(fit_exposure_slit, jobs, ncpu)):
        slits[arg] = row[0]
        sampler = SimpleNamespace(chain=plot['chain'], acceptance_fraction=plot['facc'])
        pdf = mk_emcee_plots(pdf, slits, nexp, arg, sampler, plot['wave'], plot['flux'], plot['model'], mask, ivar=plot['ivar'])

    pdf.close()
    plt.close('all')

    return slits
    

######################################################

def run_emcee(data_dir, slits, mask, outfile, clobber=0, ncpu=1):
    
    logfile      = data_dir + mask['maskname'][0]+'_dmost.log'
    log          = open(logfile,'a')   

    # CHAIN DIRECTORY IS NORMALLY MADE BY run_dmost_mask_setup (velocity review B5)
    os.makedirs(data_dir + '/emcee', exist_ok=True)

    # FOR EACH EXPOSURE
    for ii,spec1d_file in enumerate(mask['spec1d_filename']): 

        # READ SPEC1D FILE
        hdu         = fits.open(data_dir+'Science/'+spec1d_file)
        nslits      = np.size(slits)
        
        # READ TELLURIC FOR THIS EXPOSURE
        tfile = glob.glob(data_dir+'/dmost/telluric_'+mask['maskname'][ii]+'_'+mask['fname'][ii]+'*.fits')
        telluric = Table.read(tfile[0])

        # WRITE TO SCREEN
        SNmin = 1.5

        m = (slits['SN'][:,ii] > SNmin) & (slits['marz_flag'] < 2)
        nslits = np.sum(m)
        dmost_utils.printlog(log,'{} {} Emcee with {} slits w/SN > {}'.format(mask['maskname'][0],\
                                                                mask['fname'][ii],nslits,SNmin))

        # RUN EMCEE
        slits = emcee_allslits(data_dir, slits, mask, ii, hdu, telluric,SNmin,clobber=clobber,ncpu=ncpu)
        mask['flag_emcee'][ii] = 1
        
        # WRITE DMOST FILE
        #write_dmost(slits,mask,outfile)
        
    log.close()
    return slits, mask


    
