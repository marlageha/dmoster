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


#import numba
#from numba import njit
from numpy.core.multiarray import interp as compiled_interp


DEIMOS_RAW     = os.getenv('DEIMOS_RAW')
DEIMOS_REDUX   = os.getenv('DEIMOS_REDUX')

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
def get_poly_fit(theta, wave, flux, ivar, twave,tflux, pflux,pwave, npoly,pdf):

    # STELLAR x TELLURIC MODEL AT THE DATA WAVELENGTHS (velocity review S1)
    lam           = wave - theta[1]*0.02
    conv_int_spec = np.interp(lam, twave, tflux) * np.interp(lam*np.exp(-theta[0]/2.997924e5), pwave, pflux)


    # FIT CONTINUUM
    m  = (flux > np.percentile(flux,5)) & (flux < np.percentile(flux,99.9))
    p  = np.polyfit(wave[m],flux[m]/conv_int_spec[m],npoly,w=np.sqrt(ivar[m]))


    return p



######################################################
def lnprob_v(theta, wave, flux, ivar, twave,tflux, pflux,pwave,npoly,pfit):
 
    lp = lnprior_v(theta)

    if not np.isfinite(lp):
        return -np.inf

    return lp + lnlike_v(theta, wave, flux, ivar, twave,tflux, pflux,pwave,npoly,pfit)


######################################################
#@numba.jit(nopython=True)
def lnprior_v(theta):
   
    #v = theta[0],  w = theta[1]
    # v PRIOR +/-800 km/s, AS FOR SINGLE EXPOSURES (2026-12-08, velocity
    # review B8b: WAS +/-700). w PRIOR UNCHANGED.
    if (-800. < theta[0] < 800.) & (-60. < theta[1] < 60.):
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


    if (pfile.strip() == ''):
        pfile = 'grid1/dmost_lte_4500_5.0_-2.0_.fits'    
        print('** No template file, using default')

    # LINEAR 0.02 A GRID, SO losvd_pix = fit_lsf/0.02 IS EXACT (velocity review B12a)
    pfile    = DEIMOS_RAW + '/templates/pheonix/'+pfile
    pwave, pflux, teff, logg, feh = dmost_utils.read_template_linear(pfile)

    return pwave, pflux


######################################################
def run_sampler(sampler, p0, max_n):

       
    # POOL
    #with Pool() as pool:
    #sampler = sampler.sample(p0, iterations=max_n,progress = True)
    pos, prob, state = sampler.run_mcmc(p0, max_n,progress=False)

    
    try:
        tau = sampler.get_autocorr_time(tol=0)
        burnin = int(2 * np.max(tau))
        converged = np.all(tau * 100 < sampler.iteration)
        print(burnin, converged)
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
def run_emcee_single(data_dir, slits, mask, arg, wave, flux, ivar,\
                     twave,sm_tell, sm_pflux,plogwave,npoly,pfit,clobber=0):

    # SET GUESSES AND INITIALIZE WALKERS
    vguess    = slits['chi2_v'][arg]
    wguess    = np.mean(slits['telluric_w'][arg,:])
    if np.abs(wguess) > 40:
        wguess = 0
    # SEED FROM MASK/OBJECT/EXPOSURE SO RERUNS REPRODUCE (velocity review B8c)
    rng = np.random.RandomState(dmost_utils.emcee_seed(mask['maskname'][0], slits['objid'][arg], 'coadd'))
    ndim, nwalkers,p0         = initialize_walkers(vguess,wguess,rng=rng)

    # BACKEND FILENAME
    filename = data_dir+'/emcee/'+mask['maskname'][0]+'_'+slits['objid'][arg]+'.h5'
    if slits['objname'][arg] == 'SERENDIP':
        filename = data_dir+'/emcee/'+mask['maskname'][0]+'_'+slits['objid'][arg]+'_SERENDIP'+str(slits['serendip'][arg])+'.h5'


    # SETUP BACKEND
    backend = emcee.backends.HDFBackend(filename,name = 'coadd',read_only=False)

    # SET AND RUN SAMPLER
    erun = test_emcee_exists(filename, 'coadd')
    
    # IF SAVED CHAIN DOESN'T EXIST, OR clobber IS SET, (RE)CREATE AND RUN (velocity review B5)
    if (erun == 1) | (clobber == 1): 

        # PRE-RUN, NOT STORED, THEN REFIT THE CONTINUUM AT ITS MEDIAN (v,w)
        # (velocity review S2 and B4b)
        pre = emcee.EnsembleSampler(nwalkers, ndim, lnprob_v,\
                                  args=(wave, flux, ivar, twave,sm_tell,sm_pflux,plogwave,npoly,pfit))
        pre.random_state = rng.get_state()   # emcee's OWN MOVES, SAME SEED (B8c)
        pre.run_mcmc(p0, dmost_utils.EMCEE_PRERUN, progress=False)
        theta_pre = np.median(pre.get_chain()[dmost_utils.EMCEE_PRERUN//2:].reshape(-1,ndim),axis=0)
        try:
            pfit = get_poly_fit(theta_pre, wave, flux, ivar, twave,sm_tell,sm_pflux,plogwave,npoly,None)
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
        print('Coadd:  Reading previous chains')
        print(filename)
        sampler = emcee.EnsembleSampler(nwalkers, ndim, lnprob_v,\
                                  args=(wave, flux, ivar, twave,sm_tell,sm_pflux,plogwave,npoly,pfit),\
                                  backend=backend)
        tau   = dmost_utils.emcee_tau(sampler)
        convg = dmost_utils.emcee_converged(sampler, tau)
        # CONTINUUM AT THE STORED CHAIN'S MEDIAN, FOR THE BEST MODEL (S2)
        try:
            theta_med = np.median(sampler.get_chain()[sampler.iteration//2:].reshape(-1,ndim),axis=0)
            pfit = get_poly_fit(theta_med, wave, flux, ivar, twave,sm_tell,sm_pflux,plogwave,npoly,None)
        except Exception:
            pass

    # BURN-IN 2 tau, FLOOR 50 (S2; THE OLD COADD CODE HAD NO FLOOR)
    burnin = dmost_utils.emcee_burnin(tau)


    slits['coadd_converge'][arg] = convg
    slits['coadd_burnin'][arg]   = burnin
    slits['coadd_f_acc'][arg]    = np.mean(sampler.acceptance_fraction)
    slits['coadd_nsamp'][arg]    = sampler.iteration   # STEPS USED (S2)
     
    theta  = [np.mean(sampler.chain[:, burnin:, i])  for i in [0,1]]


    zp = dmost_utils.VELOCITY_ZP   # Gaia/APOGEE ZERO POINT, DEFINED ONCE (velocity review B8a)
    vhelio_avg = np.mean(mask['vhelio'])

    for ii in [0,1]:
        mcmc = np.percentile(sampler.chain[:,burnin:, ii], [15.8, 50, 84])
        if (ii==0):
            slits['coadd_v'][arg]       = mcmc[1] + vhelio_avg - zp 
            slits['coadd_v_err16'][arg] = mcmc[0] + vhelio_avg - zp 
            slits['coadd_v_err84'][arg] = mcmc[2] + vhelio_avg - zp 
            slits['coadd_v_err'][arg]   = (mcmc[2] - mcmc[0])/2.

        if (ii==1):
            slits['coadd_w'][arg]     = mcmc[1] 
            slits['coadd_w_err'][arg] = (mcmc[2] - mcmc[0])/2.

    # CALCULATE SKEW/KERTOSIS
    chain  = np.array(sampler.chain[:,burnin:, 0]).flatten()
    slits['coadd_kertosis'][arg] = kurtosis(chain)
    slits['coadd_skew'][arg]     = skew(chain)


    # DETERMINE IF MCMC WAS SUCCESSFUL
    # SHAPE TEST ONLY FOR v_err >= 0.3 km/s (2026-12-08, velocity review B10)
    slits['coadd_good'][arg] = dmost_utils.emcee_is_good(slits['coadd_skew'][arg], slits['coadd_kertosis'][arg],
                                                         slits['coadd_f_acc'][arg], slits['coadd_v_err'][arg])

    # pfit: THE CONTINUUM ACTUALLY USED (REFIT AFTER THE PRE-RUN, S2)
    return sampler, slits, theta, burnin, vhelio_avg, pfit 


######################################################

def fit_coadd_slit(job):
    '''
    emcee fit of one slit's collate1d coadd (velocity review S4: split from
    coadd_emcee_allslits so it can run in a worker process). job =
    (data_dir, row, mask, telluric, clobber), row a one-row copy of the slit
    table. Returns the updated row and what the QA plots need.
    '''
    data_dir, slits, mask, telluric, clobber = job
    arg = 0



    # READ COADDED DATA
    jhdu = fits.open(data_dir+'/collate1d_flex/'+slits['collate1d_filename'][arg])

    jwave,jflux,jivar, SN = dmost_utils.load_coadd_collate1d(slits[arg],jhdu) 
    wave_lims = dmost_utils.vignetting_limits(slits[arg],0,jwave)

    wave = jwave[wave_lims]
    flux = jflux[wave_lims]
    ivar = jivar[wave_lims]

    # CORRECT CHIP GAP
    fcorr = slits['chip_gap_corr_collate1d'][arg]
    bwave_gap = np.median(slits['chip_gap_b'][arg,:])
    flux,ivar = dmost_utils.correct_chip_gap(fcorr,bwave_gap,wave,flux,ivar)

    # MASK PIXELS THAT CANNOT BE STELLAR (velocity review B12g)
    ivar = dmost_utils.mask_bad_pixels(flux,ivar)


    # READ STELLAR TEMPLATE 
    pwave,pflux = read_best_template(slits['chi2_tfile'][arg])


    # CONTINUUM POLYNOMIAL SET BY SN LIMITS
    npoly = 5
 
    # PARAMETERS -- USE MEAN LSF
    m         = slits['fit_lsf'][arg,:] > 0
    losvd_pix = np.mean(slits['fit_lsf'][arg,m])/ 0.02


    # TRIM WAVELENGTH OF TEMPLATES TO SPEED UP COMPUTATION
    dmin = np.min(wave) - 20
    dmax = np.max(wave) + 20
    mt = (telluric['wave'] > dmin) & (telluric['wave']<dmax)
    # TEMPLATE NEEDS +/-800 km/s (~25 A AT 9300 A) BEYOND THE DATA (S1)
    mp = (pwave > dmin-15) & (pwave<dmax+15)


    # SMOOTH TEMPLATES
    sm_pflux  = scipynd.gaussian_filter1d(pflux[mp],losvd_pix,truncate=3)
    pwave     = pwave[mp]

    sm_tell   = scipynd.gaussian_filter1d(telluric['flux'][mt],losvd_pix,truncate=3)
    twave=telluric['wave'][mt]

    # RESAMPLE THE SMOOTHED MODELS TO 0.05 A FOR SPEED (velocity review S1)
    pwave, sm_pflux = dmost_utils.resample_model(pwave, sm_pflux)
    twave, sm_tell  = dmost_utils.resample_model(twave, sm_tell)


    vguess    = slits['chi2_v'][arg]
    wguess    = np.mean(slits['telluric_w'][arg,:])
    if np.abs(wguess) > 40:
        wguess = 0

    pfit = get_poly_fit([vguess, wguess], wave, flux, ivar, twave,\
                                          sm_tell,sm_pflux,pwave, npoly,None)


    # RUN EMCEE!!
    ###################
    t0 = time.time()
    sampler, slits, theta, burnin,vhelio_avg, pfit  = run_emcee_single(data_dir, slits, mask, arg, wave, flux, ivar,\
                               twave,sm_tell, sm_pflux,pwave,npoly,pfit,clobber=clobber)
    t1=time.time()
    print('Time = {:0.5f}'.format(t1-t0))
    ###################



    # MAKE BEST MODEL 
    model = mk_single_model(theta, wave, flux, ivar, twave,sm_tell, \
                        sm_pflux,pwave, npoly,pfit)
         

    # SAVE QUALITY OF FIT INFO
    slits['coadd_lnprob'][arg] = np.sum((flux - model)**2 * ivar)/(np.size(flux)-3)

    plot = dict(chain=sampler.chain, facc=sampler.acceptance_fraction, burnin=burnin,
                vhelio_avg=vhelio_avg, wave=wave, flux=flux, ivar=ivar, model=model)
    return slits, plot


def mk_coadd_plots(pdf, slits, arg, plot):
    '''QA pages for one coadd fit (made in the main process, velocity review S4).'''
    sampler    = SimpleNamespace(chain=plot['chain'], acceptance_fraction=plot['facc'])
    burnin     = plot['burnin']
    vhelio_avg = plot['vhelio_avg']
    wave, flux, model = plot['wave'], plot['flux'], plot['model']

    fig, (ax1, ax2) = plt.subplots(1, 2,figsize=(20,5))


    for ii in range(20):
        ax1.plot(sampler.chain[ii,:,0]+vhelio_avg, color="k",linewidth=0.5)
    ax1.axvline(burnin,label='burnin')
    ax1.set_title('f_acc = {:0.3f}  v = {:0.2f}'.format(np.mean(sampler.acceptance_fraction),slits['coadd_v'][arg]))

    for ii in range(20):
        ax2.plot(sampler.chain[ii,:,1], color="k",linewidth=0.5)
    ax2.axvline(burnin)
    ax2.set_title('w = {:0.2f}  converge = {}'.format(slits['coadd_w'][arg],slits['coadd_converge'][arg]))

    err = (slits['emcee_v_err84'][arg,:] - slits['emcee_v_err16'][arg,:])/2.
    str1 = ['{:0.1f}'.format(x) for x in slits['emcee_v'][arg,:]]
    str2 = ['{:0.1f}'.format(x) for x in err]
    str3 = ['{:0.2f}'.format(x) for x in slits['emcee_f_acc'][arg,:]]
    ax1.legend(title='v = '+', '.join(str1)+'\nverr ='+', '.join(str2)+'\nfacc ='+', '.join(str3), loc=3,fontsize=11)


    

    pdf.savefig()
    plt.close(fig)


    # PLOT SPECTRUM
    fig, ax = plt.subplots(figsize=(20,5))
    plt.rcParams.update({'font.size': 14})
    # PIXELS EXCLUDED FROM THE FIT (ivar = 0, INCLUDING THE B12g MASK) MARKED IN RED
    dmost_utils.plot_qa_spectrum(ax,wave,flux,plot['ivar'],color='k',label='spectrum',lw=0.8)
    plt.plot(wave,model,'r',linewidth=0.8,alpha=0.8,label='model')
    plt.title('{}   SN = {:0.1f}   chi2 = {:0.1f}'.format(slits['objname'][arg],slits['collate1d_SN'][arg],\
                                              slits['coadd_lnprob'][arg]))

    plt.legend(title='det={}  xpos={}\n chip gap = {:0.2f}'.format(slits['det'][arg,0],\
                         int(slits['spat_pixpos'][arg,0]),slits['chip_gap_corr_collate1d'][arg]),loc=1)

    pdf.savefig()
    plt.close(fig)

    # PLOT CORNER
    labels=['v','w']
    ndim=2

    samples   = sampler.chain[:, burnin:, :].reshape((-1, ndim))
    samples[:,0]  = samples[:,0] + vhelio_avg - dmost_utils.VELOCITY_ZP
    fig = corner.corner(samples, labels=labels,show_titles=True,quantiles=[0.158, 0.5, 0.84])

    pdf.savefig()
    plt.close('all')



    return pdf
    

######################################################

# COLUMNS WRITTEN BY A COADD FIT (ALL FILLED WITH -999 IN dmost_create_maskfile)
COADD_FIT_COLUMNS = ['coadd_v','coadd_w','coadd_v_err','coadd_w_err','coadd_v_err16','coadd_v_err84',
                     'coadd_f_acc','coadd_converge','coadd_burnin','coadd_nsamp','coadd_lnprob',
                     'coadd_skew','coadd_kertosis','coadd_good']

def run_coadd_emcee(data_dir, slits, mask, outfile, clobber=0, ncpu=1):
    '''
    Run the coadd when single exposure fails
    '''    

    logfile      = data_dir + mask['maskname'][0]+'_dmost.log'
    log          = open(logfile,'a')   


    # CHAIN DIRECTORY IS NORMALLY MADE BY run_dmost_mask_setup (velocity review B5)
    os.makedirs(data_dir + '/emcee', exist_ok=True)

    file  = data_dir+'/QA/coadd_emcee_'+mask['maskname'][0]+'.pdf'
    pdf   = matplotlib.backends.backend_pdf.PdfPages(file)
 
    # READ THE AVERAGE TELLURIC
    tfile = glob.glob(data_dir+'/dmost/telluric_'+mask['maskname'][0]+'_'+mask['fname'][0]+'*.fits')
    telluric = Table.read(tfile[0])
       

    # COADD FIT ONLY WHERE ITS VELOCITY CAN BE USED (velocity review S3):
    # dmost_utils.coadd_needed(), THE SAME RULE combine_exp USES. THE OLD
    # coadd_threshold() WAS COMMENTED OUT, SO EVERY SLIT WITH 1.5 < SN < 30 WAS
    # FIT (39,369 FITS, 20% OF ALL). THE SN < 30 LIMIT IS DROPPED: BRIGHT STARS
    # WITH NO GOOD EXPOSURE (409) NOW GET A COADD FIT. THE EXPOSURE FITS MUST
    # BE RUN FIRST (run_dmost DOES).
    SNmin = 1.5
    nexp  = mask['nexp'][0]

    need = np.array([(slt['collate1d_SN'] > SNmin) & dmost_utils.is_good_slit(slt,remove_galaxies=1) &
                     dmost_utils.coadd_needed(slt) for slt in slits])
    nprov = np.sum(need & (np.sum(slits['emcee_good'] == 1, axis=1) > 0))
    print()
    dmost_utils.printlog(log,'{}  Coadd emcee for {} slits (SN > {}; no good exposure, {} with good exposures: some rejected at SN >= {}, or random error > {} km/s [PROVISIONAL])'.format(\
                         mask['maskname'][0],np.sum(need),SNmin,nprov,dmost_utils.COADD_SN_MIN,dmost_utils.COADD_EXP_ERR_MAX))

    # NOT FIT: RESET EVERY COADD FIT COLUMN TO ITS dmost_create_maskfile FILL
    # VALUE, SO A RESULT FROM AN EARLIER RUN CANNOT BE USED OR MISTAKEN FOR A
    # NEW ONE (velocity review, 2026-12-09). coadd_flag IS SET LATER BY
    # combine_exp AND IS LEFT ALONE.
    skip = ~need
    for col in COADD_FIT_COLUMNS:
        slits[col][skip] = -999

    # FIT IN map_slits, SERIAL OR PARALLEL; COLLECT AND PLOT IN SLIT ORDER (S4)
    tell = {'wave':np.asarray(telluric['wave']), 'flux':np.asarray(telluric['flux'])}
    args = np.where(need)[0]
    jobs = [(data_dir, slits[ii:ii+1].copy(), mask, tell, clobber) for ii in args]
    for ii, (row, plot) in zip(args, dmost_utils.map_slits(fit_coadd_slit, jobs, ncpu)):
        slits[ii] = row[0]
        pdf = mk_coadd_plots(pdf, slits, ii, plot)
            
            
    log.close()
    pdf.close()
    plt.close('all')
    mask['flag_coadd'][:] = 1

        
    return slits, mask


    
