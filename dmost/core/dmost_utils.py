import numpy as np
import os

from astropy.table import Table
from astropy.io import ascii,fits

from astropy.time import Time
from astropy.coordinates import SkyCoord, EarthLocation
from astropy import units as u
from astroplan import  Observer


import matplotlib.backends.backend_pdf
import matplotlib.pyplot as plt
import zlib
import scipy.ndimage


######################################################
# VELOCITY ZERO POINT (km/s), SUBTRACTED FROM EVERY EXPOSURE AND COADD
# VELOCITY. SET FROM A COMPARISON WITH Gaia AND APOGEE VELOCITIES (commit
# 6351d5b, 2025-04-29). DEFINED ONCE HERE (2026-12-08, velocity review B8a).
# TODO: RECOMPUTE WITH Gaia DR4 AND APOGEE AFTER THE RERUN (follow-up F3).
VELOCITY_ZP = 0.1

# emcee QUALITY CUT (velocity review B10): THE SKEW/KURTOSIS TEST IS APPLIED
# ONLY WHEN THE VELOCITY ERROR IS AT LEAST THIS (km/s, = THE EXPOSURE FLOOR
# sys_exp_flr). BELOW IT THE POSTERIOR IS ~0.03-0.1 km/s WIDE AND ITS SHAPE
# (KURTOSIS ~2 FROM THE 0.02 A MODEL GRID) IS IRRELEVANT; THOSE FITS AGREE
# WITH THE STAR'S OTHER EXPOSURES TO ~0.5 km/s. f_acc > 0.69 ALWAYS APPLIES.
EMCEE_SHAPE_ERR_MIN = 0.3
F_ACC_MIN           = 0.69


######################################################
# PHOENIX TEMPLATES ON A LINEAR 0.02 A GRID (velocity review B12a/d).
# THE TEMPLATE FILES (notebooks/prepare_pheonix_templates.ipynb) ARE
# UNSMOOTHED AND UNIFORM IN log(lambda), 0.652 km/s PER PIXEL = 0.0137 A AT
# 6300 A AND 0.0185 A AT 8500 A. THE CODE SMOOTHS THEM WITH
# sigma_pix = fit_lsf / 0.02, WHICH IS ONLY RIGHT ON A 0.02 A GRID: ON THE
# NATIVE GRID THEY WERE SMOOTHED 8% TOO LITTLE AT THE CaT AND 31% AT 6300 A.
# RESAMPLING ONTO 0.02 A WHEN READING MAKES fit_lsf/0.02 EXACT AT EVERY
# WAVELENGTH AND PUTS THE TEMPLATES ON THE TELLURIC GRID. CACHED PER PATH
# (float32) SO EACH FILE IS READ ONCE PER PROCESS.
TEMPLATE_DWAVE   = 0.02
_TEMPLATE_CACHE  = {}

def read_template_linear(path):
    '''
    Returns (wave, flux, teff, logg, feh) for a PHOENIX template file, with
    wave on a linear TEMPLATE_DWAVE grid (A, air).
    '''
    if path not in _TEMPLATE_CACHE:
        data   = fits.open(path)[1].data
        lwave  = np.exp(np.array(data['wave']).flatten())
        lflux  = np.array(data['flux']).flatten()
        w0     = np.ceil(lwave[0] / TEMPLATE_DWAVE) * TEMPLATE_DWAVE
        wave   = np.arange(w0, lwave[-1], TEMPLATE_DWAVE)
        flux   = np.interp(wave, lwave, lflux).astype(np.float32)
        _TEMPLATE_CACHE[path] = (wave, flux, float(np.ravel(data['teff'])[0]),
                                 float(np.ravel(data['logg'])[0]), float(np.ravel(data['feh'])[0]))
    return _TEMPLATE_CACHE[path]


######################################################
# MODEL GRID FOR THE emcee LIKELIHOOD (velocity review S1): AFTER SMOOTHING
# TO THE INSTRUMENTAL LSF (sigma ~0.4 A) THE TEMPLATE AND TELLURIC ARE
# RESAMPLED TO 0.05 A (8 POINTS PER sigma). THE LIKELIHOOD COST SCALES WITH
# THE GRID LENGTH: 0.95 -> 0.22 ms PER CALL; BEST v CHANGED < 0.03 km/s IN
# TESTS (0.1 A MOVED v BY UP TO 0.2 km/s). NATIVE float64, SO interp DOES
# NOT CONVERT THE BIG-ENDIAN FITS COLUMNS ON EVERY CALL.
MODEL_DWAVE = 0.05

def resample_model(wave, flux, step=MODEL_DWAVE):
    wave = np.asarray(wave, dtype=np.float64)
    grid = np.arange(wave[0], wave[-1], step)
    return grid, np.interp(grid, wave, np.asarray(flux, dtype=np.float64))


######################################################
# ADAPTIVE emcee RUN LENGTH (velocity review S2). tau IS 23-33 STEPS AT
# EVERY S/N, SO THE OLD FIXED 3000 STEPS WAS 80-120 tau. A 300-STEP PRE-RUN
# (NOT STORED) IS FOLLOWED BY THE CONTINUUM REFIT (B4b); THE STORED CHAIN
# THEN RUNS IN 250-STEP CHUNKS UNTIL N >= 50 tau WITH tau STABLE TO 5%,
# MIN 1000, MAX 3000 STEPS. TESTED ON 12 del1A STARS (S/N 3-240): 1550-2050
# STEPS, 30-48% FASTER, v WITHIN 0.06 sigma, SAME ERRORS.
EMCEE_PRERUN    = 300
EMCEE_CHUNK     = 250
EMCEE_MIN_STEPS = 1000
EMCEE_MAX_STEPS = 3000
EMCEE_NTAU      = 50
EMCEE_TAU_TOL   = 0.05
EMCEE_BURN_MIN  = 50


def emcee_tau(sampler):
    '''Largest autocorrelation time over parameters, or nan.'''
    try:
        return float(np.max(sampler.get_autocorr_time(tol=0)))
    except Exception:
        return np.nan


def emcee_burnin(tau):
    '''Burn-in of 2 tau, at least EMCEE_BURN_MIN (the pre-run removes the start-up transient).'''
    if not np.isfinite(tau):
        return EMCEE_BURN_MIN
    return max(EMCEE_BURN_MIN, int(2*tau))


def run_emcee_chunks(sampler, state):
    '''
    Run sampler from state in EMCEE_CHUNK steps until converged or
    EMCEE_MAX_STEPS. Returns (converged 0/1, tau).
    '''
    tau_old = np.inf
    while True:
        state = sampler.run_mcmc(state, EMCEE_CHUNK, progress=False)
        n     = sampler.iteration
        tau   = emcee_tau(sampler)
        if np.isfinite(tau) & (n >= EMCEE_MIN_STEPS) & (n >= EMCEE_NTAU*tau) & \
           (np.abs(tau_old - tau)/tau < EMCEE_TAU_TOL):
            return 1, tau
        if n >= EMCEE_MAX_STEPS:
            return 0, tau
        tau_old = tau


def emcee_converged(sampler, tau):
    '''Stopping criterion for a stored chain read back from disk.'''
    return int(np.isfinite(tau) and (sampler.iteration >= EMCEE_NTAU*tau))


######################################################
# BAD PIXELS (velocity review B12g). STELLAR ABSORPTION CAN ONLY LOWER THE
# FLUX, SO A PIXEL FAR BELOW ZERO, OR FAR ABOVE THE LOCAL CONTINUUM, IS NOT
# STELLAR (COADD ARTIFACTS, SATURATION, COSMICS, SKY RESIDUALS). THE collate1d
# 'mask' COLUMN FLAGS NONE OF THEM. EXAMPLES: scl6 1011179 (TWO PIXELS AT
# -87/-112 sigma PULLED chi2_v TO -430 INSTEAD OF +99 km/s); BRIGHT GC STARS
# WITH PIXELS AT +/-1e10 COUNTS (TEMPLATE chi2 ~1e12, NO FINAL VELOCITY).
# TEST ON 179 GC-MASK STARS: AT THE CLUSTER VELOCITY 40 -> 125 OF 139 PROBLEM
# STARS; 40 WELL-FIT CONTROLS UNCHANGED (dv <= 0.2 km/s, SAME TEMPLATES).
# ON WELL-FIT COADDS IT MASKS A MEDIAN OF 0 / 5 / 46 PIXELS AT S/N <10 / 10-100 / >100.
# THE REFERENCE LEVEL IS A RUNNING 90th PERCENTILE (UPPER ENVELOPE), NOT THE
# MEDIAN: INSIDE THE TELLURIC A AND B BANDS THE MEDIAN FALLS FAR BELOW THE
# CONTINUUM, AND A MEDIAN REFERENCE MASKED A MEDIAN OF 38 REAL BAND PIXELS
# PER TELLURIC STAR (79 STARS, S/N 30-155); THE PERCENTILE MASKS 0 (MAX 26).
# NEGATIVE CUT (velocity review B12h, 2026-12-09): AGAINST THE MEASURED NOISE,
# sigma_meas = 1.4826 x RUNNING MEDIAN (BADPIX_WIDTH) OF |flux - RUNNING MEDIAN|,
# STILL BELOW ZERO. WAS flux < -5 x STATED sigma (1/sqrt(ivar)): WHEN ivar
# UNDERESTIMATES THE NOISE (SPURIOUS SERENDIPS, NOISE UP TO 27x STATED) THAT
# MASKED EVERY NEGATIVE EXCURSION (UP TO 39% OF PIXELS, ONE-SIDED) AND THE FIT
# FOUND +/-1 km/s VELOCITIES IN NOISE (del1A SERENDIP slit 58). BELOW ZERO, NOT
# BELOW THE RUNNING MEDIAN: A MEDIAN REFERENCE MASKED 37% OF Ca TRIPLET CORE
# PIXELS AT S/N > 25. TEST, 583 COADDS + 1976 EXPOSURES OF STARS WITH VELOCITIES
# (8 MASKS), 5 sigma: A-BAND 0 / B-BAND 1 / CaT 0 PIXELS MASKED AT S/N > 25;
# 0.16% OF PIXELS AT S/N < 5 (3 sigma 0.37%, 7 sigma 0.08%); NO STAR > 5% MASKED.
BADPIX_NEG_SIGMA = 5.     # flux < -5 sigma_meas
BADPIX_FLAG_FRAC = 0.05   # > 5% OF USED COADD PIXELS MASKED: SLIT FLAGGED (flag_badpix)
BADPIX_POS_SIGMA = 10.    # flux > running 90th percentile + 10 sigma ...
BADPIX_POS_FRAC  = 0.2    # ... AND > 1.2 x running 90th percentile
BADPIX_WIDTH     = 101    # running-filter width (pixels)
BADPIX_PCT       = 90     # running-filter percentile


def measured_sigma(flux):
    '''Per-pixel noise measured from the spectrum: 1.4826 x running median
    (BADPIX_WIDTH) of |flux - running median|.'''
    flux = np.asarray(flux, dtype=float)
    med  = scipy.ndimage.median_filter(flux, BADPIX_WIDTH, mode='nearest')
    return 1.4826*scipy.ndimage.median_filter(np.abs(flux - med), BADPIX_WIDTH, mode='nearest')


def bad_pixel_fraction(flux, ivar):
    '''Fraction of pixels with ivar > 0 that bad_pixels() masks.'''
    good = np.asarray(ivar, dtype=float) > 0
    if not np.any(good):
        return 0.
    return float(np.mean(bad_pixels(flux, ivar)[good]))


def bad_pixels(flux, ivar):
    '''Boolean array: pixels that cannot be stellar (see above).'''
    flux = np.asarray(flux, dtype=float)
    sig  = np.sqrt(np.clip(np.asarray(ivar, dtype=float), 0, None))
    ref  = scipy.ndimage.percentile_filter(flux, BADPIX_PCT, BADPIX_WIDTH, mode='nearest')
    neg  = flux < -BADPIX_NEG_SIGMA*measured_sigma(flux)
    pos  = ((flux - ref)*sig > BADPIX_POS_SIGMA) & (flux > (1+BADPIX_POS_FRAC)*np.abs(ref))
    return neg | pos


def plot_qa_spectrum(ax, wave, flux, ivar, color='k', label='spectrum', lw=0.9, pad=0.1):
    '''
    QA plots (velocity review, 2026-12-09): draw a spectrum with the pixels
    excluded from the fit (ivar = 0: bad_pixels() and pixels with no data)
    left out of the line and marked as thin orange ticks along the bottom of
    the plot; the y range is set from the used pixels only. Returns the used mask.
    '''
    wave = np.asarray(wave, float); flux = np.asarray(flux, float)
    good = np.asarray(ivar, float) > 0
    if np.sum(good) < 10:
        ax.plot(wave, flux, color=color, lw=lw, label=label)
        return good
    ax.plot(wave, np.where(good, flux, np.nan), color=color, lw=lw, label=label)
    lo, hi = np.percentile(flux[good], [0.1, 99.9])
    lo, hi = lo - pad*(hi-lo), hi + pad*(hi-lo)
    ax.set_ylim(lo, hi)
    bad = ~good
    if np.any(bad):
        # MARKERS ALWAYS ALONG THE BOTTOM OF THE PLOT (y IN AXES FRACTION)
        ax.plot(wave[bad], np.full(np.sum(bad), 0.015), '|', color='#f47230', ms=7, mew=0.5,
                transform=ax.get_xaxis_transform(), clip_on=False, zorder=5,
                label='masked pixels ({})'.format(int(np.sum(bad))))
    return good


def mask_bad_pixels(flux, ivar):
    '''Return a copy of ivar with bad_pixels() set to zero.'''
    ivar = np.array(ivar, dtype=float, copy=True)
    ivar[bad_pixels(flux, ivar)] = 0.
    return ivar


######################################################
# WHEN TO USE (AND RUN) THE COADD VELOCITY (velocity review S3, 2026-12-09)
# Against 8,086 independent repeat velocities, the combined good exposures are
# as accurate as the coadd at every random error, number of good exposures,
# good fraction and per-exposure S/N; the coadd's value is for stars with NO
# good exposure. Rule (option A): coadd only when no exposure is good.
# PROVISIONAL (option B, user request): also when the exposures' combined
# RANDOM error exceeds COADD_EXP_ERR_MAX. Not supported by the current data
# (91 stars above 7 km/s); REVISIT AND PROBABLY REMOVE after the test runs.
# The rule uses random errors only, so it does not depend on sys_mult/sys_flr.
COADD_EXP_ERR_MAX = 15.   # km/s  PROVISIONAL, see above
#
# OPTION C (velocity review S3c, user 2026-12-09): ALSO THE COADD WHEN SOME
# FITTED EXPOSURES WERE REJECTED, IF collate1d_SN >= COADD_SN_MIN AND THE COADD
# AGREES WITH THE GOOD EXPOSURES WITHIN COADD_AGREE_NSIG (RANDOM ERRORS).
# REPEAT TEST (stage2, stars with some exposures rejected): AT S/N 5-10 THE
# COADD'S REAL SCATTER IS 5.5 vs 6.3 km/s (N 335), AT 10-25 6.2 vs 6.5 (N 208);
# AT S/N < 5 IT IS WORSE (3-5: 7.9 vs 6.7, N 118; < 3: 13.1 vs 4.2, N 16) WITH
# ERRORS UNDERESTIMATED ~1.8x, SO BELOW S/N 5 THE EXPOSURES ARE KEPT.
COADD_SN_MIN      = 5.    # collate1d_SN
COADD_AGREE_NSIG  = 3.


def exposure_combined_rand_err(obj):
    '''Random error (km/s) of the weighted mean of the good exposures, or nan.'''
    good = obj['emcee_good'] == 1
    if not np.any(good):
        return np.nan
    err = (obj['emcee_v_err84'][good] - obj['emcee_v_err16'][good])/2.
    return float(np.sqrt(1./np.sum(1./err**2)))


def exposure_combined_v(obj):
    '''Weighted mean velocity of the good exposures (random errors), or nan.'''
    good = obj['emcee_good'] == 1
    if not np.any(good):
        return np.nan
    w = 1./((obj['emcee_v_err84'][good] - obj['emcee_v_err16'][good])/2.)**2
    return float(np.sum(w*obj['emcee_v'][good])/np.sum(w))


def some_exposures_rejected(obj):
    '''True if at least one exposure was fit (emcee_f_acc > 0) but not good.'''
    fitted = obj['emcee_f_acc'] > 0
    return bool(np.any(fitted & (obj['emcee_good'] != 1)))


def coadd_needed(obj):
    '''
    True if the coadd fit should be run: no good exposure (S3 option A);
    some fitted exposures rejected at collate1d_SN >= COADD_SN_MIN (option C);
    or, PROVISIONALLY, the good exposures' combined random error >
    COADD_EXP_ERR_MAX (option B). Whether the fit is then used: use_coadd().
    '''
    ngood = np.sum(obj['emcee_good'] == 1)
    if ngood == 0:
        return True
    if (obj['collate1d_SN'] >= COADD_SN_MIN) and some_exposures_rejected(obj):
        return True
    return bool(exposure_combined_rand_err(obj) > COADD_EXP_ERR_MAX)


def use_coadd(obj):
    '''
    True if combine_exp should take the coadd velocity (coadd fit good):
    no good exposure; option C, with the coadd within COADD_AGREE_NSIG of the
    good exposures' weighted mean (random errors); or option B (provisional).
    '''
    if obj['coadd_good'] != 1:
        return False
    ngood = np.sum(obj['emcee_good'] == 1)
    if ngood == 0:
        return True
    if exposure_combined_rand_err(obj) > COADD_EXP_ERR_MAX:
        return True
    if (obj['collate1d_SN'] >= COADD_SN_MIN) and some_exposures_rejected(obj):
        ec = (obj['coadd_v_err84'] - obj['coadd_v_err16'])/2.
        dv = obj['coadd_v'] - exposure_combined_v(obj)
        return bool(np.abs(dv) < COADD_AGREE_NSIG*np.hypot(ec, exposure_combined_rand_err(obj)))
    return False


######################################################
# PARALLEL SLIT FITS (velocity review S4). Slits are independent and each has
# its own chain file (maskname_objid[_SERENDIPn].h5, unique on all 699 masks),
# so the slits of ONE exposure (or the coadds) can run in parallel. Exposures
# of the same slit share a chain file and must NOT run in parallel. Seeds
# depend on mask/objid/exposure (B8), so results do not depend on ncpu.
def map_slits(func, jobs, ncpu=1):
    '''
    Yield func(job) for each job, in the order of jobs. ncpu <= 1 runs in
    this process; otherwise a 'spawn' process pool of min(ncpu, njobs).
    '''
    if (ncpu is None) or (ncpu <= 1) or (len(jobs) <= 1):
        for job in jobs:
            yield func(job)
        return
    import multiprocessing
    ctx = multiprocessing.get_context('spawn')
    with ctx.Pool(min(int(ncpu), len(jobs))) as pool:
        for result in pool.imap(func, jobs, chunksize=1):
            yield result


def emcee_is_good(skew_v, kurt_v, f_acc, v_err):
    shape_ok = (np.abs(kurt_v) < 1) & (np.abs(skew_v) < 1)
    if v_err < EMCEE_SHAPE_ERR_MIN:
        shape_ok = True
    return int(shape_ok & (f_acc > F_ACC_MIN))


######################################################
# REPRODUCIBLE RANDOM SEED FOR ONE emcee FIT (velocity review B8c):
# A FIXED FUNCTION OF MASK, OBJECT AND EXPOSURE, SO A RERUN GIVES IDENTICAL
# CHAINS WHATEVER ORDER THE SLITS ARE RUN IN.
def emcee_seed(maskname, objid, tag):
    key = '{}|{}|{}'.format(str(maskname).strip(), str(objid).strip(), str(tag).strip())
    return zlib.crc32(key.encode())



######################################################
# HELIOCENTRIC CORRECTION FOR KECK
# ADD THIS CORRECTION TO MEASURED VELOCITY
######################################################
def deimos_helio(mjd,ra,dec):
    '''
    Heliocentric velocity correction for Keck 
    
    Parameters
    ----------
    mjd: float
        mjd date of observatiom
    ra: float
        right ascension of observation
    dec: float
        declination of observation
    
    Returns
    -------
    vhelio
        heliocentric velocity correction
        This should be ADDED to the measured velocity
    '''
    t = Time(mjd,format='mjd')
    r = np.median(ra)
    d = np.median(dec)
    sc = SkyCoord(r,d, unit=(u.deg,u.deg))

    keck = Observer.at_site('keck')
    keck = EarthLocation.of_site('Keck Observatory')
    heliocorr = sc.radial_velocity_correction('heliocentric',obstime=t, location=keck)

    vhelio = heliocorr.to(u.km/u.s) * (u.s/u.km)

    return vhelio


#######################################################
# CALC SN
#######################################################
def calc_SN(pn, hdu):

    # TRY SPECTRUM AND CALCULATE SN
    try:
        SN = np.median(hdu[pn].data['OPT_COUNTS'] * np.sqrt(hdu[pn].data['OPT_COUNTS_IVAR']))
    except:
        SN=0
        
    return SN

#######################################################
def find_chip_gap(flux):

    mflux =0
    pix_min,pix_max = int(flux.size/2), int(flux.size/2)
    while mflux == 0:
        pix_min = pix_min-1
        mflux   = flux[pix_min]
    last_zero_pix_min = pix_min +1

    mflux =0
    while mflux == 0:
        pix_max = pix_max+1
        mflux   = flux[pix_max]
    last_zero_pix_max = pix_max -1

    pix_min_final = last_zero_pix_min -4
    pix_max_final = last_zero_pix_max +4

    return pix_min_final,pix_max_final


#######################################################
def correct_chip_gap(fcorr,bwave_gap,wave,flux,ivar):

    # CORRECTION IS APPLIED TO BLUE CHIP
    if (fcorr != -1):
        m = wave < bwave_gap
        flux[m] = fcorr * flux[m]
        ivar[m] = ivar[m]/fcorr**2

    return flux, ivar


#######################################################
#  LOAD A SPECTRUM
######################################################
def load_spectrum(slit,nexp,hdu,vacuum=0,vignetted = 0,fix_flux = 1):


    pn = slit['slitname'][nexp]

    try:
        # READ IN DATA FROM SPEC1D, TRIM INNER ENDS
        tmp_wave = hdu[pn].data['OPT_WAVE'][10:-10]
        all_flux = hdu[pn].data['OPT_COUNTS'][10:-10]
        all_sky  = hdu[pn].data['OPT_COUNTS_SKY'][10:-10]
        all_ivar = hdu[pn].data['OPT_COUNTS_IVAR'][10:-10]

        fitwave  = slit['fit_slope'][nexp]*tmp_wave + slit['fit_b'][nexp]
        vwave = tmp_wave - fitwave

        # CONVERT PYPEIT OUTPUT WAVELENGTHS FROM VACUUM TO AIR
        all_wave = vwave
        if (vacuum == 0):
            all_wave = vwave / (1.0 + 2.735182E-4 + 131.4182 / vwave**2 + 2.76249E8 / vwave**4)



        # FIND CHIP GAP
        pix_min, pix_max = find_chip_gap(all_flux)        



        # REMOVE CRAZY  VALUES
        sn = all_flux * np.sqrt(all_ivar)
        m1 = (all_wave > np.min(all_wave)+100) & (all_wave < np.max(all_wave)-100)
        m2 = (all_wave > 7580) & (all_wave < 7700)
        m3 = all_ivar != 0.0
        m4 = (sn > np.percentile(sn,0.1)) & (sn < np.percentile(sn,99.9))


        m=np.median(sn[m1&~m2&m3&m4])
        s=np.std(sn[m1&~m2&m3&m4])
        mm = (sn > 10.*s + m) | (sn < m-15.*s)

        mask = mm | (sn < -10)

        if (fix_flux == 1):
            all_flux[mask] = np.nanmedian(all_flux)
            all_ivar[mask] = 0


          # FIX CHIP GAP
            med1 = np.nanmedian(all_flux[pix_min-50:pix_min])
            med2 = np.nanmedian(all_flux[pix_max:pix_max+50])
            all_flux[pix_min:pix_max] = np.nanmedian(all_flux)
            all_ivar[pix_min:pix_max] = 0.

        if (np.sum(mm) > 50):
            print('  Removing more than 50 pixels of data: {} {}'.format(nexp,pn))
            
        
       
    except:
        print('  No data!')
        n=8172
        all_wave=np.zeros(n)
        all_flux=np.zeros(n)
        all_ivar=np.zeros(n)
        all_sky=np.zeros(n)

    return all_wave,all_flux,all_ivar,all_sky

##################################################
# LOAD COLLATE1D SPECTRUM
def load_coadd_collate1d(slit,hdu,vacuum=0,vignetted = 0,flexure=0,chip_gap =1):

    SN = 0
    data = hdu[1].data
    try:

        tmp_wave = data['wave']
        all_flux = data['flux']
        all_ivar = data['ivar']

        # AVERAGE FLEXURE -- OFF BY DEFAULT (2026-12-08, velocity review B13):
        # THE collate1d_flex COADDS ARE BUILT FROM spec1d FILES THAT
        # write_spec1d_flexure HAS ALREADY FLEXURE-CORRECTED, SO flexure=1
        # CORRECTED THEM TWICE (EXTRA SHIFT MEDIAN 3.4 km/s, >10 km/s FOR 15%
        # OF STARS; OFFSET chi2_v BY UP TO ~20 km/s). USE flexure=1 ONLY FOR
        # UNCORRECTED (collate1d/) COADDS.
        vwave = tmp_wave 
        if (flexure == 1):
            mfit = np.median(slit['fit_slope'])
            bfit = np.median(slit['fit_b'])
            fitwave  = mfit*tmp_wave + bfit
            vwave    = tmp_wave - fitwave



        # CONVERT PYPEIT OUTPUT WAVELENGTHS FROM VACUUM TO AIR
        all_wave = vwave
        if (vacuum == 0):
            all_wave = vwave / (1.0 + 2.735182E-4 + 131.4182 / vwave**2 + 2.76249E8 / vwave**4)


        # TRIM CHIP GAPS (NEEDS FLEXURE TO RUN)
        if (chip_gap == 1):
            rpix = np.median(slit['chip_gap_r'])
            bpix = np.median(slit['chip_gap_b'])
            mr = np.abs(all_wave-rpix) < 1
            all_wave = np.delete(all_wave,mr)
            all_flux = np.delete(all_flux,mr) 
            all_ivar = np.delete(all_ivar,mr) 

            mb = np.abs(all_wave-bpix) < 1
            all_wave = np.delete(all_wave,mb)
            all_flux = np.delete(all_flux,mb) 
            all_ivar = np.delete(all_ivar,mb) 


        # TRIM ENDS
        all_wave=all_wave[5:-15]
        all_flux=all_flux[5:-15]
        all_ivar=all_ivar[5:-15]

        # REMOVE CRAZY  VALUES
        sn = all_flux*np.sqrt(all_ivar)
        cmask = (sn > np.percentile(sn,0.1)) & (sn < np.percentile(sn,99.9))

        m=np.median(sn[cmask])
        s=np.std(sn[cmask])
        mm = (sn > 25.*s + m) | (sn < m-20.*s)
        #all_flux[mm] = np.median(all_flux)
        #all_ivar[mm] = 1e-6
        if (np.sum(mm) > 50):
            print('  Removing more than 50 pixels of data')
        
        SN = np.median(all_flux*np.sqrt(all_ivar))


    except:
        print('no data!')
        n=8172
        all_wave=np.zeros(n)
        all_flux=np.zeros(n)
        all_ivar=np.zeros(n)
        all_sky=np.zeros(n)

    return all_wave,all_flux,all_ivar, SN



####################################################
def vignetting_limits(slit,nexp,wave):
    
    # DEFAULT SET TO FULL WAVELENGTH RANGE
    vwave_min = np.min(wave)
    vwave_max = np.max(wave)

    xpos = slit['spat_pixpos'][nexp]
    det  = slit['det'][nexp]

    # A SLIT NOT OBSERVED IN THE REQUESTED EXPOSURE (E.G. A SERENDIP
    # ABSENT FROM THE FIRST EXPOSURE OF A MULTI-EXPOSURE MASK) COMES BACK
    # WITH A MASKED `det` VALUE. np.ma.masked PROPAGATES THROUGH == AND &
    # AS A MASKED RESULT RATHER THAN A PLAIN bool, WHICH RAISES TypeError
    # BELOW INSTEAD OF JUST BEING FALSY (FOUND 2026-08-27, leoa/SERENDIP).
    # NO DETECTOR INFO FOR THIS EXPOSURE MEANS NO VIGNETTING CORRECTION
    # CAN BE DETERMINED -- FALL BACK TO THE DEFAULT FULL WAVELENGTH RANGE.
    if np.ma.is_masked(det):
        return (wave > vwave_min) & (wave < vwave_max)

    # FITS STRING COLUMNS COME BACK AS numpy.bytes_ (E.G. b'MSC04'), WHICH
    # IS NEVER EQUAL TO A str LITERAL IN PYTHON 3 -- DECODE SO THE
    # DETECTOR COMPARISONS BELOW ACTUALLY MATCH. WITHOUT THIS, NEITHER
    # CONDITION EVER FIRES AND THE VIGNETTING CORRECTION SILENTLY NEVER
    # APPLIES.
    if isinstance(det, bytes):
        det = det.decode()

    # FOR DETECTOR 1+5, APPLY VIGNETTING FIT
    if (det == 'MSC01') & (xpos < 1350):
        p5 = [ 1.05254130e-04, -4.26541379e-01 , 4.20569201e+02] 
        pfit5 = np.poly1d(p5)
        wlim5 = pfit5(xpos) 
        fdg = 50  # fudge for blue side, needed more
        if (xpos < 500):
            fdg=100
        vwave_min = np.min(wave) + wlim5  + fdg 
        vwave_max = np.max(wave) - wlim5



    # FOR DETECTOR 4+8, APPLY VIGNETTING FIT
    if (det == 'MSC04') & (xpos > 700):
        p8=[ 1.37190021e-04, -3.30255017e-02, -6.38328134e+00]  
        pfit8 = np.poly1d(p8)
        wlim8 = pfit8(xpos)
    
        vwave_min = np.min(wave) + wlim8
        vwave_max = np.max(wave) - wlim8
            

    if vwave_max > 9600:
        vwave_max = 9600

    # RETURN NON-VIGNETTED WAVELENGTH REGION
    wave_lims = (wave > vwave_min) & (wave < vwave_max)
    

    return wave_lims




#############################################################
def is_good_slit(slit,nexp=-1,remove_galaxies=0,remove_seredips=0):
    
    is_good = True
    
    # REMOVE BAD ARC SOLUTIONS
    large_arc_rms = 0.4
    if (slit['rms_arc'] > large_arc_rms):
        is_good = False


    # VISUAL FLAG FOR BAD DATA
    if slit['marz_flag'] == 2:
        is_good = False

    # REMOVE GALAXIES
    if (slit['marz_flag'] > 2) & (remove_galaxies > 0):
        is_good = False

    # REMOVE SEREDIPS
    if (slit['serendip'] > 0) & (remove_seredips > 0):
        is_good = False

    # SLITS WITH A NEGATIVE MEDIAN COADD FLUX (velocity review N1):
    # SET IN THE TEMPLATE STAGE; NO TEMPLATE, NO VELOCITY
    if ('flag_neg_flux' in slit.colnames):
        if slit['flag_neg_flux'] > 0:
            is_good = False

    # SLITS WITH > 5% OF COADD PIXELS MASKED AS BAD (velocity review B12h):
    # SET IN THE TEMPLATE STAGE; NO TEMPLATE, NO VELOCITY
    if ('flag_badpix' in slit.colnames):
        if slit['flag_badpix'] > 0:
            is_good = False

        
    # THIS FLAG IS SET WHEN AN EXPOSURE HAS NO DATA
    if (nexp != -1):
        if (slit['flag_skip_exp'][nexp] > 0):
            is_good = False
            
            
    return is_good

#############################################################
def printlog(file,mssg):

    print(mssg)
    file.write(mssg+'\n')



#############################################################
def write_dmost(slits,mask,outfile):

    hdup = fits.PrimaryHDU(np.float32([1,2]))
    hdu1 = fits.BinTableHDU(mask,name = 'mask')
    hdu2 = fits.BinTableHDU(slits,name = 'slits')
    fhdu = fits.HDUList([hdup, hdu1,hdu2])
    fhdu.writeto(outfile,overwrite=True)
    

#############################################################    
def read_dmost(outfile):
    
    hdu   = fits.open(outfile)
    mask  = Table(hdu[1].data)
    slits = Table(hdu[2].data)


    return slits, mask
