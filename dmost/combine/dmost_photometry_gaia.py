#!/usr/bin/env python

import numpy as np
import os,sys
    
from astropy.coordinates import SkyCoord


from astropy.table import Table
from astropy import units as u
from astropy.io import ascii,fits

from sfdmap2 import sfdmap
from scipy.stats import truncnorm


###########################################
# IC10: E(B-V)_true = 0.78 +/- 0.06 (Sanna et al. 2008, ApJ 688, L69; HST), cf. 0.75-0.80
# (Massey & Armandroff 1995). SFD98 gives 1.2-1.6 across the field at b = -3 deg.
EBV_OVERRIDE = {'IC10': 0.78 / 0.86}

# Legacy Survey north/south split: BASS+MzLS (northern) imaging at Dec >= 32.375 deg.
LS_NORTH_DEC = 32.375

# g-r estimated from r-i (stellar locus) for stars with r,i but no g is clipped to
# the RGB range (2026-10-24).
GR_EST_MIN, GR_EST_MAX = 0.3, 1.3

# FAINT LIMIT OF THE CaT [Fe/H] CALIBRATION: M_V < 3, WITH A 0.05 mag TOLERANCE SO
# STARS AT THE EDGE (e.g. Dra2, M_V = 3.016, 3.018) ARE NOT LOST TO M_V UNCERTAINTY
# (2026-10-23, M. Geha).
CAT_MV_MAX = 3.05


###########################################
# GAIA RELEASE (2026-12-07, M. Geha): DR3 -> DR4 for both the astrometry/RV match
# (match_gaia) and the last-resort photometry gap-filler. Files are
# $DEIMOS_RAW/Gaia_DR4/gaia_dr4_<Name2>.csv. DR4 stores missing values as 0, not NaN.
GAIA_DR = 'DR4'

def gaia_file_name(obj):
    DEIMOS_RAW = os.getenv('DEIMOS_RAW')
    return DEIMOS_RAW + '/Gaia_' + GAIA_DR + '/gaia_' + GAIA_DR.lower() + '_' + obj['Name2'] + '.csv'


# GAIA DR4 EXTINCTION LAW (ESA/Gaia DPAC "Gaia DR4 extinction law", 2026-12-02,
# https://www.cosmos.esa.int/web/gaia/dr4-extinction-law; Fitzpatrick et al. 2019 curve,
# Danielski et al. 2018 method). "HRD top" fit (giants), parameterised by X = (BP-RP)0:
#   k = A_X/A0 = a1 + a2 X + a3 X^2 + a4 X^3 + a5 A0 + a6 A0^2 + a7 A0^3 + a8 X A0 + a9 A0 X^2 + a10 X A0^2
# valid -0.04 < X < 2.4 (X clipped to this range when evaluating k).
# A0 = 3.1 * 0.86 * E(B-V)_SFD: the 0.86 (Schlafly & Finkbeiner 2011) puts Gaia on the same
# reddening scale as the DR11 DECam dereddening; with it, the Gaia->DECam residuals show
# no E(B-V) dependence (feh_cat_calib/scripts/test_gaia_dr4_extinction_fit.py).
# Replaces constant R_G, R_BP, R_RP = 2.740, 3.374, 2.035 (Casagrande & VandenBerg 2018).
GAIA_EXT_COEFFS = {
    'kG':  [0.996898797497605, -0.151094627275088, 0.00811617845966533, 0.00112388078578777,
            -0.0363954139970322, 0.00130039018650358, -1.86964650912223e-05, 0.0101370461019502,
            -0.000626857658939816, -0.00022281792408866],
    'kBP': [1.15588695424893, -0.0847034443494809, -0.0299568774254392, 0.0136453881270554,
            -0.0224302212705318, 0.000845604831344987, -1.40405387422941e-05, 0.00704640717690994,
            -0.000584177059485871, -0.000162600404315635],
    'kRP': [0.661617310222284, -0.0177305774130661, -0.00149216519867709, -0.0012617107464187,
            -0.00698893222373617, 5.96121926238673e-05, 1.20439040076972e-06, 0.000130762479473564,
            0.000186623080546118, 7.04484751088209e-06]}
GAIA_EXT_XRANGE = (-0.04, 2.4)
GAIA_EXT_A0_PER_EBV = 3.1 * 0.86


def _gaia_k(c, X, A0):
    X = np.clip(X, *GAIA_EXT_XRANGE)
    return (c[0] + c[1]*X + c[2]*X**2 + c[3]*X**3 + c[4]*A0 + c[5]*A0**2 + c[6]*A0**3
            + c[7]*X*A0 + c[8]*A0*X**2 + c[9]*X*A0**2)


def deredden_gaia(G, BP, RP, ebv, niter=10):
    """Iteratively deredden Gaia G, BP, RP with the DR4 law. ebv = raw SFD E(B-V).
    Returns G0, (BP-RP)0."""
    G, BP, RP, ebv = (np.asarray(v, float) for v in (G, BP, RP, ebv))
    A0 = GAIA_EXT_A0_PER_EBV * ebv
    X = BP - RP
    for _ in range(niter):
        X = (BP - RP) - (_gaia_k(GAIA_EXT_COEFFS['kBP'], X, A0) - _gaia_k(GAIA_EXT_COEFFS['kRP'], X, A0))*A0
    return G - _gaia_k(GAIA_EXT_COEFFS['kG'], X, A0)*A0, X


# GAIA DR4 -> DECam g,r,i TRANSFORM (2026-12-07, M. Geha;
# feh_cat_calib/scripts/plot_gaia_dr4_transform.py, v7: DR4 re-download, excess cut on C-0.11). m_DECam,0 - G0 as a natural
# (restricted) cubic spline in (BP-RP)0, Harrell parameterisation: cubic between the
# knots, linear outside the outer knots. Fit to 9,147 ls_dr11 stars (dmost_alldata
# 20261026; RUWE < 1.4; BP/RP flux-excess cut) with 0.4 < (BP-RP)0 < 2.6, 3-sigma clipped,
# dereddened as in deredden_gaia. Clipped RMS within the fill range: g 0.053, r 0.028,
# i 0.035 mag. Fill range (BP-RP)0 = 0.5-2.4 with those errors; 0.0-0.5 and 2.4-3.0 are
# linear extrapolation with the old large errors (phot_source 'gaiafit_extrap').
GAIA2DECAM_KNOTS = np.array([0.5, 1.0, 1.5, 1.8, 2.1, 2.4])
GAIA2DECAM_COEFFS = {
    'g': [-0.09438262106308332, 0.5082330903927742, 1.3603283265546484, -3.0032268006200606, -0.7078414242155423, 6.073199104134582],
    'r': [0.04712985051923767, -0.14667412563888324, 0.07609915074494152, 0.42490914007608016, 1.4220667157187514, -4.634464567895734],
    'i': [0.1958719238664667, -0.47352139729119225, -0.05870944984409498, 0.5668603241968488, -3.4537248620541683, 8.149976032885105]}
GAIA2DECAM_FILL    = (0.5, 2.4)    # (BP-RP)0: fitted range, small errors
GAIA2DECAM_EXTRAP  = (0.0, 3.0)    # (BP-RP)0: linear extrapolation, large errors
GAIA2DECAM_ERR        = {'g': 0.053, 'r': 0.028, 'i': 0.035}
GAIA2DECAM_ERR_EXTRAP = {'g': 0.191, 'r': 0.134, 'i': 0.218}
GAIA_FILL_EBV_MAX  = 1.0           # no Gaia fill at higher E(B-V) (e.g. Ter5)
# DR4 BP/RP EXCESS FACTOR C = (F_BP + F_RP)/F_G RUNS ~0.11 HIGHER THAN DR3's FOR THE SAME STARS (median
# DR4-DR3: Sgr +0.106, Dra +0.110, UMi +0.113; crowded N7089 +0.055), so the EDR3 Riello et al. (2021)
# limits are applied to C - GAIA_EXCESS_DR4_OFFSET (2026-12-07, M. Geha).
GAIA_EXCESS_DR4_OFFSET = 0.11 if GAIA_DR == 'DR4' else 0.0


def get_ebv(allspec,pandas = 0, sdss = 0, ps1 = 0):

    DEIMOS_RAW  = os.getenv('DEIMOS_RAW')
    print(DEIMOS_RAW)

    # scaling=1.0 -> raw SFD98, no Schlafly & Finkbeiner 2011 recalibration.
    # DR11's own 'ebv' column is raw SFD98 (confirmed 2026-08-24, M. Geha,
    # against the Legacy Survey docs); sfdmap2's default scaling=0.86 applies
    # the SF11 recalibration and was silently mismatched with DR11 and with
    # the DECam coefficients below, which were calibrated for SFD98.
    sdf_ext = sfdmap.SFDMap(DEIMOS_RAW+'SFDmaps/', scaling=1.0)
    EBV     = sdf_ext.ebv(allspec['RA'],allspec['DEC'])

    allspec['EBV'] = EBV

    # OBJECT-LEVEL E(B-V) OVERRIDE (2026-09-26, M. Geha). Values are on the SFD98 scale used by
    # the coefficients below, i.e. E(B-V)_true / 0.86 (Schlafly & Finkbeiner 2011).
    name = str(allspec['system_name'][0]).strip() if 'system_name' in allspec.colnames else ''
    if name in EBV_OVERRIDE:
        allspec['EBV'] = EBV_OVERRIDE[name]

    #https://www.legacysurvey.org/dr10/catalogs/#galactic-extinction-coefficients
    # table 6:   https://iopscience.iop.org/article/10.1088/0004-637X/737/2/103/pdf

    # THESE ARE WHAT DELVE AND DES ARE USING
    #   Ar = 2.140 * allspec['EBV']
    #   Ag = 3.185 * allspec['EBV']

    # THESE ARE USED in ls_dr10, ls_dr11, and decaps -- DECam-native, SFD98 scale.
    # Ai corrected 2026-09-02 (M. Geha): was 1.58, a transcription slip from
    # the Schlafly & Finkbeiner 2011 Table 6 value below. Verified against
    # DR11 itself (mag_i - dered_mag_i)/ebv on ~1M real stars across 3
    # fields = 1.592 exactly (std ~1e-5); Ag/Ar already matched DR11 exactly.
    Ai = 1.592 * allspec['EBV']
    Ar = 2.165 * allspec['EBV']
    Ag = 3.214 * allspec['EBV']

    # From Ibata+ 2014 (PANDAS/CFHT MegaCam system), scaled by 0.86 (2026-
    # 08-25, M. Geha) -- Ibata+2014's coefficients were empirically
    # validated (2026-08-24) using SF11-recalibrated E(B-V), not the raw
    # SFD98 this function now returns everywhere. See
    # research_log_2026-08-25.html.
    if (pandas == 1):
        Ai = 2.080 * 0.86 * allspec['EBV']
        Ag = 3.793 * 0.86 * allspec['EBV']

    # SDSS native ugriz -- Schlafly & Finkbeiner 2011, Table 6, applied to
    # SFD98 E(B-V) (confirmed 2026-08-24 to match SDSS DR14's own
    # EXTINCTION_G/R/I columns exactly). Deredden SDSS mags in this native
    # system BEFORE any transform_sdss2decals color transform, not after --
    # see research_log_2026-08-24.html for justification.
    if (sdss == 1):
        Ai = 1.698 * allspec['EBV']
        Ar = 2.285 * allspec['EBV']
        Ag = 3.303 * allspec['EBV']

    # PS1 native grizy -- Schlafly & Finkbeiner 2011, Table 6 (2026-08-25,
    # M. Geha), applied to SFD98 E(B-V). Deredden PS1 mags in this native
    # system BEFORE transform_ps12decals, same reasoning as sdss=1 above.
    if (ps1 == 1):
        Ai = 1.682 * allspec['EBV']
        Ar = 2.271 * allspec['EBV']
        Ag = 3.172 * allspec['EBV']

    return allspec, Ar, Ag, Ai
    

###########################################
def calc_MV_star(allspec,obj):
    
    # DISTANCE MODULUS AND REDDENING
    dmod = 5.*np.log10(obj['Dist_kpc']*1e3) - 5.


    # SDSS Jordi 2006
    # V = allspec['gmag_o'] - 0.565*gr_o -0.016

    # Abbott et al. 2021 (DES DR2), ApJS 255, 20
    # https://iopscience.iop.org/article/10.3847/1538-4365/ac00b3
    # Appendix B, Eq. B8 -- piecewise transformation (confirmed directly
    # against the paper 2026-08-25, M. Geha; NOT Appendix A, which is an
    # unrelated weight-averaging appendix in that paper)

    gr_o =  allspec['gmag_o'] - allspec['rmag_o']
    V    = np.zeros(np.size(gr_o))

    m1    = gr_o <= 0.2
    V[m1] =  allspec['gmag_o'][m1] - 0.465*gr_o[m1] -0.02

    m2    = (gr_o > 0.2) & (gr_o <= 0.7)
    V[m2] =  allspec['gmag_o'][m2] - 0.496*gr_o[m2] -0.015

    m3    = gr_o > 0.7
    V[m3] = allspec['gmag_o'][m3] - 0.445*gr_o[m3] -0.062

    # Only update stars with matched photometry
    m = allspec['rmag_o'] > 0
    allspec['MV_o'][m] = V[m] - dmod


    # (PANDAS objects: g,i-based V is applied at the END of this function,
    # after the missing-photometry fixes below, so nothing overwrites it.)


    ########## FIX MISSING PHOTOMETRY #############

   # GMAG ONLY
    mg1 = (allspec['rmag_err'] <= -999.0) & (allspec['gmag_err'] >0)
    mg2 = (allspec['rmag_o'] <= -999.0) & (allspec['gmag_o'] >0)
    V[mg1|mg2] =  allspec['gmag_o'][mg1|mg2]   # ASSUME gr = 0.3
    allspec['MV_o'][mg1|mg2] = V[mg1|mg2] - dmod

    # RMAG ONLY
    mr1 = (allspec['rmag_err'] > 0) & (allspec['gmag_err'] <= -999.0)
    mr2 = (allspec['rmag_o'] > 0)   & (allspec['gmag_o'] <= -999.0)
    V[mr1|mr2] =  allspec['rmag_o'][mr1|mr2]  + 0.3  # ASSUME gr = 0.3
    allspec['MV_o'][mr1|mr2] = V[mr1|mr2] - dmod
    
   # IF NO PHOTOMETRY EXISTS
    m = (allspec['rmag_err'] <= -999.0) & (allspec['gmag_err'] <= -999.0)
    allspec['MV_o'][m] = -999.0

    # r,i BUT NO g (2026-10-24, M. Geha): estimate g-r from r-i with the
    # dwarf-galaxy stellar locus (r-i = 0.4271*(g-r) - 0.0612, as for PANDAS
    # below) instead of the RMAG ONLY fallback's fixed g-r = 0.3, which put
    # red giants (g-r ~ 0.6-0.9) ~0.2-0.3 mag too faint in V.
    m_ri = (allspec['gmag_o'] < 0) & (allspec['rmag_o'] > 0) & (allspec['imag_o'] > 0)
    if np.any(m_ri):
        r_ri   = allspec['rmag_o'][m_ri]
        # clipped to the RGB range: the locus extrapolates to absurd g-r for
        # odd r-i (r-i ~ 1 -> g-r ~ 2.5), moving M_V by up to 2-3 mag
        gr_est = np.clip((r_ri - allspec['imag_o'][m_ri] + 0.0612) / 0.4271, GR_EST_MIN, GR_EST_MAX)
        g_est  = r_ri + gr_est
        V_ri = np.where(gr_est <= 0.2, g_est - 0.465*gr_est - 0.02,
               np.where(gr_est <= 0.7, g_est - 0.496*gr_est - 0.015,
                                       g_est - 0.445*gr_est - 0.062))
        allspec['MV_o'][m_ri] = V_ri - dmod


    # PANDAS OBJECTS: V FROM g,i WHEREVER BOTH ARE GOOD (2026-10-05, M. Geha).
    # PANDAS has no r of its own; the borrowed DR11/SDSS r (borrow_r_for_pandas)
    # can be far fainter than PANDAS reaches (e.g. And17 a17_00021, r=25.33+-1.56,
    # g-r=-2.3 -> M_V off by 1.5 mag). Use g,i for every star in a Phot='pandas'
    # object with 0 < gmag_err, imag_err < 0.5; everything else keeps the g,r
    # (or single-band) V above. Estimate (g-r) from (g-i) via the dwarf-galaxy
    # stellar locus (r-i = 0.4271*(g-r) - 0.0612, fit 2026-08-24,
    # research_log_2026-08-24.html) and apply the same Abbott et al. 2021
    # g,r->V transform. Runs last because the GMAG-ONLY fix above used to
    # overwrite the old no-r fallback (rmag_o stays -999), leaving V = g for
    # 3569/3585 such stars in the 20261004 build.
    if obj['Phot'] == 'pandas':
        m_gi = (allspec['gmag_o'] > 0) & (allspec['imag_o'] > 0) & \
               (allspec['gmag_err'] > 0) & (allspec['gmag_err'] < 0.5) & \
               (allspec['imag_err'] > 0) & (allspec['imag_err'] < 0.5)

        if np.any(m_gi):
            g_gi   = allspec['gmag_o'][m_gi]
            gr_est = (g_gi - allspec['imag_o'][m_gi] + 0.0612) / 1.4271

            V_est = np.zeros(np.sum(m_gi))
            e1 = gr_est <= 0.2
            V_est[e1] = g_gi[e1] - 0.465*gr_est[e1] - 0.02

            e2 = (gr_est > 0.2) & (gr_est <= 0.7)
            V_est[e2] = g_gi[e2] - 0.496*gr_est[e2] - 0.015

            e3 = gr_est > 0.7
            V_est[e3] = g_gi[e3] - 0.445*gr_est[e3] - 0.062

            allspec['MV_o'][m_gi] = V_est - dmod


    return allspec

###########################################
def calc_rproj(allspec,obj):

    sc_gal = SkyCoord(obj['RA'],obj['Dec'], unit=(u.deg, u.deg),distance = obj['Dist_kpc']*u.kpc)


    # CALCULATE STAR RADIUS FROM OBJECT CENTER
    sc_all = SkyCoord(allspec['RA'],allspec['DEC'], unit=(u.deg, u.deg),distance = obj['Dist_kpc']*u.kpc)

    sep = sc_all.separation(sc_gal)
    allspec['rproj_arcm'] = sep.arcmin

    sep3d = sc_all.separation_3d(sc_gal)
    allspec['rproj_kpc'] = sep3d.kpc 


    return allspec

###########################################
def truncated_normal(loc, scale, size, lowerbound = 0.1):
    a = (lowerbound - loc) / scale
    b = np.inf
    return truncnorm.rvs(a, b, loc=loc, scale=scale, size=size)


def calculate_FeH(V0, V0err, ew_cat, ew_cat_err, use_truncnorm = True):

    # MAG AND DISTANCE ERROR-- could improve this
    V0err     = np.sqrt(V0err**2 + 0.1**2)  # add dmod error
    Vmag0_abs = np.random.normal(loc=V0, scale=V0err, size=10000)
    
    
    # Distribute equivalent widths as Truncated Normal (cutoff at zero)
    ew_cat_distrib = truncated_normal(loc=ew_cat, scale=ew_cat_err, lowerbound = 0., size=10000)
    

    # #######Carrera 2013##########
    # [value, error]  using M_V
    #a = [-3.45,0.04]
    #b = [0.16,0.01]
    #c = [0.41,0.004]
    #d = [-0.53,0.11]
    #e = [0.019, 0.002]
    #FeH = a[0] + b[0]* mag + c[0]*CaT + d[0]*CaT**(-1.5) + e[0]*CaT*mag

    #a = np.random.normal(loc=-3.45, scale=0.04, size=5000)
    #b = np.random.normal(loc=0.16,  scale=0.01, size=5000)
    #c = np.random.normal(loc=0.41,  scale=0.004,size=5000)
    #d = np.random.normal(loc=-0.53, scale=0.11, size=5000)
    #e = np.random.normal(loc=0.019, scale=0.002,size=5000)


    # Update to Navabi+25 Coefficients
    a = np.random.normal(loc=-3.1, scale=0.05, size=10000)
    b = np.random.normal(loc=0.09, scale=0.02, size=10000)
    c = np.random.normal(loc=0.33, scale=0.01, size=10000)
    d = np.random.normal(loc=-1.01, scale=0.13, size=10000)
    e = np.random.normal(loc=0.02, scale=0.01, size=10000)

    # Calculate [Fe/H]
    FeH = a + (b * Vmag0_abs) + (c * ew_cat_distrib) + (d * ew_cat_distrib**(-1.5)) + \
                                (e * ew_cat_distrib * Vmag0_abs)
    
    masked_FeH = FeH.copy()
    masked_FeH[masked_FeH < -6] = np.nan
       
    feh_medians = np.nanpercentile(masked_FeH, [16,50,84])
    feh           = feh_medians[1]
    feh_err       = (feh_medians[2] - feh_medians[0])/2.
    feh_err_upper = feh_medians[2] - feh_medians[1]
    feh_err_lower = feh_medians[1] - feh_medians[0]

    # 0.1 dex systematic error due to scatter of the Carrera reln itself
    feh_err = np.sqrt(feh_err**2 + (0.1)**2)

    return feh,feh_err, feh_err_upper,feh_err_lower


# CALCULATE FeH FROM CaT EWs
def CaT_to_FeH(alldata):
    

    for ii,slt in enumerate(alldata): 

        alldata['ew_feh'][ii]      = -999.
        alldata['ew_feh_err'][ii]  = -999.
        if (slt['MV_o'] > -99) & (slt['ew_cat'] > 0.) & (slt['MV_o'] < CAT_MV_MAX):

            # MAGNITUDE ERRORS
            mag     = slt['MV_o']
            magerr  = slt['rmag_err']
            if magerr < 0: 
                magerr = 0.1

            # EW ERRORS    
            CaT     = slt['ew_cat']
            CaTerr  = slt['ew_cat_err']
            
            
            FeH, FeH_err, ferru,ferrl = calculate_FeH(mag, magerr, CaT, CaTerr)

            alldata['ew_feh'][ii]      = FeH
            alldata['ew_feh_err'][ii]  = FeH_err

    return alldata



###########################################
def match_gaia(obj,allspec):

    gaia_file   = gaia_file_name(obj)


    if not os.path.isfile(gaia_file):
        print('NO GAIA FILE',gaia_file)

        
    if os.path.isfile(gaia_file):

        gaia = Table.read(gaia_file)
  

        cgaia   = SkyCoord(ra=gaia['ra']*u.degree, dec=gaia['dec']*u.degree) 
        cdeimos = SkyCoord(ra=allspec['RA']*u.degree, dec=allspec['DEC']*u.degree) 
 
        idx, d2d, d3d = cdeimos.match_to_catalog_sky(cgaia)  
        foo = np.arange(0,np.size(idx),1)

        mt  = foo[d2d < 1.25*u.arcsec]
        mt2 = idx[d2d < 1.25*u.arcsec]
        allspec['gaia_source_id'][mt]     = gaia['source_id'][mt2]
        allspec['gaia_pmra'][mt]          = gaia['pmra'][mt2] 
        allspec['gaia_pmra_err'][mt]      = gaia['pmra_error'][mt2]
        allspec['gaia_pmdec'][mt]         = gaia['pmdec'][mt2] 
        allspec['gaia_pmdec_err'][mt]     = gaia['pmdec_error'][mt2]
        allspec['gaia_pmra_pmdec_corr'][mt]  = gaia['pmra_pmdec_corr'][mt2]

        allspec['gaia_parallax'][mt]      = gaia['parallax'][mt2] 
        allspec['gaia_parallax_err'][mt]  = gaia['parallax_error'][mt2]
        allspec['gaia_phot_variable_flag'][mt] = gaia['phot_variable_flag'][mt2]
        allspec['gaia_rv'][mt]            = gaia['radial_velocity'][mt2] 
        allspec['gaia_rv_err'][mt]        = gaia['radial_velocity_error'][mt2] 
        allspec['gaia_grvs_mag'][mt]      = gaia['grvs_mag'][mt2] 

        allspec['gaia_aen'][mt]           = gaia['astrometric_excess_noise'][mt2]
        # NOT IN DR4: STAYS -999
        if 'astrometric_excess_noise_sig' in gaia.colnames:
            allspec['gaia_aen_sig'][mt]   = gaia['astrometric_excess_noise_sig'][mt2]

        # DR4 unreliable_astrometry FLAG (2026-12-07): BLANK PM AND PARALLAX SO THE PM AND
        # PARALLAX MEMBERSHIP TESTS IGNORE THEM (THE STAR IS JUDGED WITHOUT THEM).
        if 'unreliable_astrometry' in gaia.colnames:
            unrel = np.isin(np.asarray(gaia['unreliable_astrometry'][mt2]).astype(str),
                            ['True', 'true', '1'])
            for c in ['gaia_pmra', 'gaia_pmra_err', 'gaia_pmdec', 'gaia_pmdec_err',
                      'gaia_pmra_pmdec_corr', 'gaia_parallax', 'gaia_parallax_err']:
                allspec[c][mt[unrel]] = -999.
            print('GAIA: blanked PM/parallax for {} stars with unreliable_astrometry'.format(np.sum(unrel)))

        # DR4 VARIABILITY (2026-12-07, M. Geha): DR4 phot_variable_flag='VARIABLE' is a
        # detection-level flag; in crowded GCs it fires on many unclassified stars (N6341:
        # 65 of 535 members, all with best_class '0'). Keep it only with a real variable-star
        # class: stored as 'VAR_<class>' (e.g. VAR_RR, VAR_LPV), which flag_variable_stars
        # uses; otherwise 'VARIABLE_NOCLASS' (class 0, GALAXY, AGN, SOLARLIKE, or S
        # short-timescale, which is dominated by crowding), which it ignores.
        if 'phot_variable_best_class' in gaia.colnames:
            fl = np.char.strip(np.asarray(gaia['phot_variable_flag'][mt2]).astype(str))
            bc = np.char.strip(np.asarray(gaia['phot_variable_best_class'][mt2]).astype(str))
            isvar = fl == 'VARIABLE'
            real  = isvar & ~np.isin(bc, ['0', '', 'GALAXY', 'AGN', 'SOLARLIKE', 'S'])
            allspec['gaia_phot_variable_flag'][mt[real]] = np.char.add('VAR_', bc[real])
            allspec['gaia_phot_variable_flag'][mt[isvar & ~real]] = 'VARIABLE_NOCLASS'

        # DR4 STORES MISSING grvs_mag AS 0
        allspec['gaia_grvs_mag'][allspec['gaia_grvs_mag'] == 0.0] = -999.


        # SET NON_DETECTED BACK TO DEFAULT
        # GAIA DEFAULTS ARE ZERO (CONFUSING!)
        m = (allspec['gaia_pmra_err']  == -999.) | (allspec['gaia_pmra_err']  == 0.0)
        allspec['gaia_pmra'][m]        = -999.
        allspec['gaia_pmra_err'][m]    = -999.
        m = (allspec['gaia_pmdec_err'] == -999.) | (allspec['gaia_pmdec_err']  == 0.0)
        allspec['gaia_pmdec'][m]       = -999.
        allspec['gaia_pmdec_err'][m]   = -999.
        m = (allspec['gaia_parallax_err'] == -999.) | (allspec['gaia_parallax_err']  == 0.0)
        allspec['gaia_parallax'][m]    = -999.
        allspec['gaia_parallax_err'][m]     = -999.
        mrv = (allspec['gaia_rv']      == -999.) | (allspec['gaia_rv_err'] <= 0)
        allspec['gaia_rv'][mrv]       = -999.
        allspec['gaia_rv_err'][mrv]   = -999.

        nrv = np.sum(allspec['gaia_rv'] > -999.)

        # SET GAIA FLAG 
        m = allspec['gaia_pmra'] > -999
        allspec['flag_gaia'][m] = 1

        print('GAIA: Matched {} stars and {} Gaia RVS'.format(np.size(mt),nrv))


    return allspec

###########################################
###########################################
# CALCULATE MAGNITUDE ERRORS FROM LEGACY FILES
def legacy_mag_err(flux, flux_ivar):

    # MINIMUM MAG ERROR
    mag_err    = np.zeros(np.size(flux))
    m          = (np.isfinite(flux_ivar)) & (flux_ivar >0)

    flux_err   = 1./np.sqrt(flux_ivar[m])
    mag_err[m] = (2.5/np.log(10.)) * (flux_err/flux[m])

    mag_err = np.sqrt(mag_err**2 + 0.02**2)

    return mag_err

def transform_sdss2decals(g_sdss, r_sdss):

    # TRANSFORMATION FROM Dey+ 2019, Appendix B
    gi = g_sdss - r_sdss +0.25

    g_decals = g_sdss + 0.0244 - 0.1183*gi + 0.0322*gi**2 - 0.0066*gi**3
    r_decals = r_sdss - 0.0005 - 0.0868*gi + 0.0287*gi**2 - 0.0092*gi**3

    return g_decals, r_decals


def transform_sdss2decam_des(g_sdss, r_sdss, i_sdss):

    # TRANSFORMATION FROM Abbott+ 2021 (DES DR2), Appendix B.1, Eq. B1,
    # SDSS -> DES, plus a flat +0.03 mag zero-point offset to bring DES
    # onto the Legacy Survey DR11 system (empirically calibrated against
    # DR11 using dwarf-field and sdss_gc crossmatches -- see
    # research_log_2026-08-25.html). Requires real measured g,r,i -- unlike
    # transform_sdss2decals, this is NOT valid with a (g-r)+0.25 proxy for
    # (g-i)/(r-i).
    gi = g_sdss - i_sdss
    ri = r_sdss - i_sdss

    g_decam = g_sdss - 0.061*gi + 0.008 - 0.03
    r_decam = r_sdss - 0.155*ri - 0.007 - 0.03
    i_decam = i_sdss - 0.166*ri + 0.032 - 0.03

    return g_decam, r_decam, i_decam


def borrow_sdss_i(ra, dec, Ai, name2):

    # Munoz g,r photometry has no i-band of its own. Where the same field
    # was also observed by SDSS, borrow real measured i for those stars so
    # transform_sdss2decam_des can be used instead of the (g-r)+0.25 proxy.
    # Ai is the per-star SDSS-native i-band extinction (already computed at
    # these positions via get_ebv(allspec, sdss=1)). Returns (i_dered,
    # i_err), both NaN where no sdss_dr14 file exists for this field, or no
    # good match/quality star is found within 1 arcsec.
    n = len(ra)
    i_dered = np.full(n, np.nan)
    i_err   = np.full(n, np.nan)

    DEIMOS_RAW = os.getenv('DEIMOS_RAW')
    path = None
    for ext in ['.fits.gz', '.fits']:
        candidate = DEIMOS_RAW + '/Photometry/sdss_dr14/sdss_dr14_' + name2 + ext
        if os.path.exists(candidate):
            path = candidate
            break
    if path is None:
        return i_dered, i_err

    try:
        sdss_i = Table.read(path)
    except Exception:
        return i_dered, i_err
    if len(sdss_i) == 0:
        return i_dered, i_err

    if 'PSFMAG_I' in sdss_i.colnames:
        clean = (np.array(sdss_i['clean']) == 1) & (np.array(sdss_i['PHOTPTYPE']) == 6)
        sdss_i = sdss_i[clean]
        if len(sdss_i) == 0:
            return i_dered, i_err
        imag_raw = np.array(sdss_i['PSFMAG_I'], dtype=float)
        imag_err = np.array(sdss_i['PSFMAGERR_I'], dtype=float)
        ra_col, dec_col = 'RA', 'DEC'
    elif 'i' in sdss_i.colnames:
        imag_raw = np.array(sdss_i['i'], dtype=float)
        imag_err = np.array(sdss_i['err_i'], dtype=float)
        ra_col, dec_col = 'ra', 'dec'
    else:
        return i_dered, i_err

    valid = np.isfinite(imag_raw) & np.isfinite(imag_err) & (imag_err > 0) & \
            (imag_err < 0.15) & (imag_raw > 10) & (imag_raw < 30)
    sdss_i = sdss_i[valid]
    imag_raw = imag_raw[valid]
    imag_err = imag_err[valid]
    if len(sdss_i) == 0:
        return i_dered, i_err

    c_target = SkyCoord(ra=np.asarray(ra)*u.degree, dec=np.asarray(dec)*u.degree)
    c_sdss   = SkyCoord(ra=np.array(sdss_i[ra_col])*u.degree, dec=np.array(sdss_i[dec_col])*u.degree)
    idx, sep, _ = c_target.match_to_catalog_sky(c_sdss)
    good = sep.arcsec < 1.0

    i_dered[good] = imag_raw[idx[good]] - Ai[good]
    i_err[good]   = imag_err[idx[good]]

    return i_dered, i_err


def borrow_r_for_pandas(ra, dec, name2):

    # PANDAS (Ibata+ 2014) has no r-band of its own. Try real DR11 r first
    # (already the target DECam system, no transform needed), then fall
    # back to SDSS DR14 r (transformed via transform_sdss2decam_des) for
    # stars DR11 doesn't cover. Returns (r_dered, r_err), NaN where neither
    # source has a good match. Coverage/consistency check: 2026-08-25,
    # research_log_2026-08-25.html -- DR11 alone covers ~7%, SDSS fallback
    # brings bright PANDAS stars to ~64% combined; where both exist they
    # agree to std~0.07 mag with no color trend.
    ra = np.asarray(ra); dec = np.asarray(dec)
    n = len(ra)
    r_dered = np.full(n, np.nan)
    r_err   = np.full(n, np.nan)
    c_target = SkyCoord(ra=ra*u.degree, dec=dec*u.degree)

    DEIMOS_RAW = os.getenv('DEIMOS_RAW')

    # --- try DR11 first ---
    dr11_path = DEIMOS_RAW + '/Photometry/legacy_DR11/ls_dr11_' + name2 + '.csv'
    if os.path.exists(dr11_path):
        try:
            d = ascii.read(dr11_path)
        except Exception:
            d = None
        if d is not None and len(d) > 0:
            good_d = (np.array(d['flux_ivar_r']) > 0) & np.isfinite(np.array(d['dered_mag_r']))
            d = d[good_d]
            if len(d) > 0:
                c_dr11 = SkyCoord(ra=np.array(d['ra'])*u.degree, dec=np.array(d['dec'])*u.degree)
                idx, sep, _ = c_target.match_to_catalog_sky(c_dr11)
                good = sep.arcsec < 0.5
                r_dered[good] = np.array(d['dered_mag_r'])[idx[good]]
                r_err[good] = legacy_mag_err(np.array(d['flux_r'])[idx[good]], np.array(d['flux_ivar_r'])[idx[good]])

    # --- SDSS DR14 fallback, only for stars DR11 didn't cover ---
    need = ~np.isfinite(r_dered)
    if np.any(need):
        sdss_path = None
        for ext in ['.fits.gz', '.fits']:
            candidate = DEIMOS_RAW + '/Photometry/sdss_dr14/sdss_dr14_' + name2 + ext
            if os.path.exists(candidate):
                sdss_path = candidate
                break
        if sdss_path is not None:
            try:
                s = Table.read(sdss_path)
            except Exception:
                s = None
            if s is not None and len(s) > 0:
                if 'PSFMAG_G' in s.colnames:
                    clean = (np.array(s['clean']) == 1) & (np.array(s['PHOTPTYPE']) == 6)
                    s = s[clean]
                    gcol,rcol,icol = 'PSFMAG_G','PSFMAG_R','PSFMAG_I'
                    gecol,recol,iecol = 'PSFMAGERR_G','PSFMAGERR_R','PSFMAGERR_I'
                    ra_col,dec_col = 'RA','DEC'
                elif 'g' in s.colnames:
                    gcol,rcol,icol = 'g','r','i'
                    gecol,recol,iecol = 'err_g','err_r','err_i'
                    ra_col,dec_col = 'ra','dec'
                else:
                    s = None
                if s is not None and len(s) > 0:
                    g_raw = np.array(s[gcol], dtype=float); r_raw = np.array(s[rcol], dtype=float); i_raw = np.array(s[icol], dtype=float)
                    ge = np.array(s[gecol], dtype=float); re = np.array(s[recol], dtype=float); ie = np.array(s[iecol], dtype=float)
                    valid = np.isfinite(g_raw)&np.isfinite(r_raw)&np.isfinite(i_raw)&(ge<0.2)&(re<0.2)&(ie<0.2)
                    s = s[valid]; g_raw=g_raw[valid]; r_raw=r_raw[valid]; i_raw=i_raw[valid]; re=re[valid]
                    if len(s) > 0:
                        c_sdss = SkyCoord(ra=np.array(s[ra_col])*u.degree, dec=np.array(s[dec_col])*u.degree)
                        idx2, sep2, _ = c_target.match_to_catalog_sky(c_sdss)
                        good2 = need & (sep2.arcsec < 1.0)
                        if np.any(good2):
                            sdf_r = sfdmap.SFDMap(DEIMOS_RAW + '/SFDmaps/', scaling=1.0)
                            ebv2 = sdf_r.ebv(ra[good2], dec[good2])
                            g_s = g_raw[idx2[good2]] - 3.303*ebv2
                            r_s = r_raw[idx2[good2]] - 2.285*ebv2
                            i_s = i_raw[idx2[good2]] - 1.698*ebv2
                            _, r_decam, _ = transform_sdss2decam_des(g_s, r_s, i_s)
                            r_dered[good2] = r_decam
                            r_err[good2] = re[idx2[good2]]

    return r_dered, r_err


def transform_ps12decals(g_ps1, r_ps1, i_ps1):

    # Defined for real measured (g-i)_PS1, not a (g-r)+0.2 proxy (fixed
    # 2026-08-25, M. Geha -- same issue as transform_sdss2decals, see
    # research_log_2026-08-25.html).
    gi = g_ps1 - i_ps1

    # g, i: refit 2026-08-31 (M. Geha) against real PAndAS photometry --
    # 26 M31-satellite fields, ~120k PAndAS/PS1_DR2-stack matched pairs
    # (previous coefficients, from a 14-field GC/DR11 crossmatch, showed a
    # real, large systematic trend with color once checked against this
    # much bigger sample: i in particular was off by >0.5 mag at the red
    # end). g: flat offset only -- binned-median trend with color was
    # noisy/inconsistent at the blue (gi<0.2) and red (gi>2.5) ends
    # (judged spurious, M. Geha), and the offset itself is stable to
    # +/-0.01 mag across three independent color sub-ranges in between, so
    # no color term was kept. i: real, well-behaved (unimodal, low-scatter
    # at all colors checked including the reddest bin) color-dependent
    # trend, cubic in gi, same functional form as before. Both are
    # extrapolated flat/cubic outside their fitted range (0.2<=gi<2.5 for
    # g, gi>=0.2 for i) rather than falling back to the old coefficients,
    # per instruction. See research_log_2026-08-31.html.
    g_decals = g_ps1 + 0.0277
    i_decals = i_ps1 + (-0.0381 + 0.0392*gi + 0.0142*gi**2 + 0.0026*gi**3)

    # r: UNCHANGED (still Dey+2019 Eq 2). A 2026-08-31 refit attempt against
    # real DR11 r found the comparison sample itself unreliable -- bimodal
    # residual distribution, ~60% of pairs in a broad contamination floor
    # unrelated to match radius (same fraction at 1.0" and 0.3"), most
    # likely a PS1 crowded-field photometry issue (individual "bad" pairs
    # are positionally well-matched, not mismatches) rather than a real
    # color term. Not adopted -- see research_log_2026-08-31.html.
    r_decals = r_ps1 + 0.00495 - 0.08435*gi + 0.03222*gi**2 - 0.01140*gi**3

    return g_decals, r_decals, i_decals


def _rcs_basis(x, knots=GAIA2DECAM_KNOTS):
    """Natural (restricted) cubic spline basis, Harrell parameterisation: [1, x, s_1..s_{K-2}]."""
    x = np.asarray(x, float); k = knots; K = len(k); norm = (k[-1] - k[0])**2
    p3 = lambda u: np.clip(u, 0, None)**3
    cols = [np.ones_like(x), x]
    for j in range(K - 2):
        cols.append((p3(x - k[j]) - p3(x - k[-2])*(k[-1] - k[j])/(k[-1] - k[-2])
                     + p3(x - k[-1])*(k[-2] - k[j])/(k[-1] - k[-2])) / norm)
    return np.vstack(cols).T


def transform_gaia2decals(G0, bp_rp0):
    """Gaia DR4 (G0, (BP-RP)0, dereddened with deredden_gaia) -> DECam g,r,i (dereddened).
    See GAIA2DECAM_* above. The DR3-era cubic (2026-08-28, RMS 0.19/0.13/0.22) is in git
    history before 2026-12-07."""
    B = _rcs_basis(bp_rp0)
    return tuple(np.asarray(G0, float) + B @ np.array(GAIA2DECAM_COEFFS[b]) for b in 'gri')


def _has_data(path):
    """True only for a real, non-empty file. Several bulk-download runs
    (2026-08-31 PS1 batch) left 0-byte files for objects where the query
    failed silently (e.g. PS1's southern footprint edge) -- a plain
    os.path.isfile() check let those through and crashed ascii.read()
    with an unguessable-format error, taking down the whole
    combine_masks() call for that object (found 2026-09-01 via
    For/Hyd2/N5824/Scl). Used by every gap-filler stage below."""
    return os.path.isfile(path) and os.path.getsize(path) > 0


# PER-OBJECT MATCH RADIUS (2026-10-23, M. Geha): the standard radius is 1.25"
# for every catalog. These objects have DEIMOS slit positions offset from PS1
# by ~0.5-1.6" (Pal7 median 1.6", 75% of its PS1 matches fall at 1.25-2.25";
# N6656 20%, N6366 14%), so they keep the 2.25" radius formerly used for all
# PanS1-primary objects. M32 is tighter for crowding (see match_photometry).
MATCH_RADIUS_OVERRIDE = {'M32': 0.5, 'Pal7': 2.25, 'N6656': 2.25, 'N6366': 2.25}


def ps1_stack_match(obj, allspec, rad, only_missing=True):
    """Match DEIMOS stars to the local PS1 DR2 stack catalog and fill
    dereddened, DECam-transformed g,r,i (2026-10-23, M. Geha). One rule
    for PS1 everywhere -- the PanS1-primary branch and every gap-filler --
    replacing a primary branch that used raMean/decMean, no
    primaryDetection cut, g,r err < 0.5 and a 2.25" radius:
    one row per objID (primaryDetection row, else bestDetection row; no
    duplicate detections from overlapping skycells), stack positions (mean position where the stack one is
    missing), real r,i < 28 (g optional), no error cut, per-star radius rad
    (Quantity array; 2" for serendips). With only_missing,
    fills only stars with no g yet. Tag 'PS1_DR2'."""
    ps1_file = os.getenv('DEIMOS_RAW') + '/Photometry/PanS/PanS1_'+obj['Name2']+'.csv'
    if not _has_data(ps1_file):
        return allspec
    pans = ascii.read(ps1_file)
    # r,i REQUIRED, g OPTIONAL (2026-10-24, M. Geha): was g,r,i all required,
    # which dropped faint red giants PS1 detects in r,i but not g (e.g. 15
    # Cas III members at r~22.5). Such stars keep r,i with g = -999; they
    # still count as "no photometry" for membership (no g -> no CMD test),
    # but now get M_V from r (calc_MV_star r-only branch) and a CaT [Fe/H].
    m = (pans['rPSFMag'] > -900) & (pans['iPSFMag'] > -900) & \
        (pans['rPSFMag'] < 28) & (pans['iPSFMag'] < 28)
    pans = pans[m]
    # PRIMARY-OR-BEST (2026-10-24, M. Geha): one row per objID, chosen from
    # its primaryDetection / bestDetection rows. In the And19 file 12% of objIDs have no primary row
    # (dropped entirely before); 6,197 of those (3.6% of all objIDs) have a
    # best row and are recovered (e.g. And19 a19_03521: one row, primary=0,
    # best=1, 37 detections, 0.13" from the slit).
    # Among an objID's primary/best rows, one with g wins (then primary over
    # best), so a g-less primary row never hides a best row that has g.
    prim = np.asarray(pans['primaryDetection'] == 1)
    best = np.asarray(pans['bestDetection'] == 1)
    gcol = np.asarray(pans['gPSFMag'], float)
    hasg = (gcol > -900) & (gcol < 28)
    if not np.any(prim | best):
        return allspec
    pans = pans[prim | best]
    prio = (4*hasg + 2*prim + best)[prim | best]
    o = np.lexsort((-prio, np.asarray(pans['objID'])))
    first = np.r_[True, np.asarray(pans['objID'])[o][1:] != np.asarray(pans['objID'])[o][:-1]]
    pans = pans[o[first]]
    stack = (pans['raStack'] > -900) & (pans['decStack'] >= -90) & (pans['decStack'] <= 90)
    ra  = np.where(stack, pans['raStack'], pans['raMean'])
    dec = np.where(stack, pans['decStack'], pans['decMean'])
    ok  = (ra > -900) & (dec >= -90) & (dec <= 90)
    pans, ra, dec = pans[ok], ra[ok], dec[ok]
    if len(pans) == 0:
        return allspec

    # TWO-PASS MATCH (2026-10-24): rows with g first; a star with no g-row
    # within rad may then take an r,i-only row, but only if it has no r and
    # no i yet (so an r,i-only PS1 row never displaces a farther g,r,i match
    # or an earlier stage's r,i).
    gall = np.asarray(pans['gPSFMag'], float)
    rows_g = np.flatnonzero((gall > -900) & (gall < 28))
    cdeimos = SkyCoord(ra=allspec['RA']*u.degree, dec=allspec['DEC']*u.degree)
    need = (allspec['gmag_o'] < 0) if only_missing else np.ones(len(allspec), bool)
    idx = np.zeros(len(allspec), int)
    dcut = np.zeros(len(allspec), bool)
    if len(rows_g):
        ig, dg, _ = cdeimos.match_to_catalog_sky(SkyCoord(ra=ra[rows_g]*u.degree, dec=dec[rows_g]*u.degree))
        mg = (dg < rad) & need
        idx[mg], dcut[mg] = rows_g[ig[mg]], True
    ia, da, _ = cdeimos.match_to_catalog_sky(SkyCoord(ra=ra*u.degree, dec=dec*u.degree))
    mri = (da < rad) & need & ~dcut & (allspec['rmag_o'] < 0) & (allspec['imag_o'] < 0)
    idx[mri], dcut[mri] = ia[mri], True
    mt = np.flatnonzero(dcut)
    if len(mt) == 0:
        return allspec

    # PS1-native reddening, dereddened BEFORE the transform to DECam
    allspec, Ar, Ag, Ai = get_ebv(allspec, ps1=1)
    g_ps1 = pans['gPSFMag'][idx[dcut]] - Ag[mt]
    r_ps1 = pans['rPSFMag'][idx[dcut]] - Ar[mt]
    i_ps1 = pans['iPSFMag'][idx[dcut]] - Ai[mt]
    # No g: transform with (g-i) estimated from (r-i) via the dwarf-galaxy
    # stellar locus used for PAndAS (r-i = 0.4271*(g-r) - 0.0612).
    g_raw = np.asarray(pans['gPSFMag'][idx[dcut]], float)
    hg = (g_raw > -900) & (g_raw < 28)
    ri = r_ps1 - i_ps1
    g_for_tr = np.where(hg, g_ps1, i_ps1 + np.clip((ri + 0.0612)/0.4271, GR_EST_MIN, GR_EST_MAX) + ri)
    g_decals, r_decals, i_decals = transform_ps12decals(g_for_tr, r_ps1, i_ps1)

    allspec['gmag_o'][mt] = np.where(hg, g_decals, -999.)
    allspec['rmag_o'][mt] = r_decals
    allspec['imag_o'][mt] = i_decals
    allspec['gmag_err'][mt] = np.where(hg, pans['gPSFMagErr'][idx[dcut]], -999.)
    allspec['rmag_err'][mt] = pans['rPSFMagErr'][idx[dcut]]
    allspec['imag_err'][mt] = pans['iPSFMagErr'][idx[dcut]]
    # 7-char tag to fit the fixed-width phot_source column
    allspec['phot_source'][mt] = 'PS1_DR2'
    return allspec


###########################################
###########################################
def match_photometry(obj,allspec):
    
    DEIMOS_RAW      = os.getenv('DEIMOS_RAW')

    # POPULATE EBV
    nall            = np.size(allspec)
    nobj            = np.sum(allspec['v_err'] >= 0)
    nstar           = np.sum(allspec['v_err'] > 0)

    # DEFINE MATCHING LENGTH
    dm = 1.25

    # M32-SPECIFIC REDUCED MATCH RADIUS (2026-09-01, M. Geha): M32's
    # extreme crowding gives a Poisson chance-alignment risk of ~23% at
    # the standard 1.25" (local PS1 source density near M32's center) --
    # reduced to 0.5" drops that to ~4%. See research_log_2026-08-31.html.
    dm = MATCH_RADIUS_OVERRIDE.get(obj['Name2'], dm)

    # GAIA LAST-RESORT MATCH RADIUS (2026-09-10, M. Geha): widened from
    # the shared `dm` (1.25") to 1.5" specifically for the Gaia gap-filler
    # below -- found via And1, where 2 otherwise-clean Gaia matches sat
    # at 1.47"/1.49", just outside the standard radius. Left at M32's
    # tighter 0.5" there too, since that value exists specifically to
    # suppress chance alignment in a crowded field and widening it would
    # reintroduce the same risk it was added to fix.
    dm_gaia = 0.5 if obj['Name2'] == 'M32' else 1.5

    # SERENDIP MATCH RADIUS (2026-10-24, M. Geha): serendipitous sources
    # (positions from the 2D spectra, less accurate than mask-design target
    # positions) match at 2" in every catalog -- was 2" only as a second pass
    # in the ls_dr11 and munozf branches, the standard radius everywhere else.
    # Never smaller than the object's target radius; M32 keeps 0.5" for
    # crowding. rad / rad_gaia are per-star radii used by every match below.
    is_ser = np.asarray(allspec['serendip'] == 1)
    if obj['Name2'] == 'M32':
        dm_serendip, dm_serendip_gaia = dm, dm_gaia
    else:
        dm_serendip      = max(dm, 2.0)
        dm_serendip_gaia = max(dm_gaia, 2.0)
    rad      = np.where(is_ser, dm_serendip, dm) * u.arcsec
    rad_gaia = np.where(is_ser, dm_serendip_gaia, dm_gaia) * u.arcsec

  #####################
    ### PRIMARY SOURCE:   LEGACY DR11 (replaces DR10 -- DR11 has native
    #   griz for our targets, confirmed empirically: 5 spot-checked
    #   objects spanning dec -23 to +67 all had >=98% finite i-band rows,
    #   despite the Legacy Survey docs describing i-band as DECam(south)-
    #   only in general. https://www.legacysurvey.org/decamls/)
    #   Using dereddened AB magnitudes in DECAM system
    if obj['Phot'] == 'ls_dr11':
        file = DEIMOS_RAW + '/Photometry/legacy_DR11/ls_dr11_'+obj['Name2']+'.csv'
        ls_dr11 = ascii.read(file)

        ls_dr11.rename_column('dered_mag_g', 'gmag')
        ls_dr11.rename_column('dered_mag_r', 'rmag')
        ls_dr11.rename_column('dered_mag_i', 'imag')

        # REPLACE MISSING VALUES: inf, AND (2026-10-24) mag <= 0 or zero
        # inverse variance -- northern (BASS/MzLS, no i filter) rows store
        # dered_mag_i = 0 with flux_ivar_i = 0, which passed the old
        # isfinite-only check and became imag_o = 0.0 with a 0.02 error.
        for b in 'gri':
            m = np.isfinite(ls_dr11[b+'mag']) & (ls_dr11[b+'mag'] > 0) & (ls_dr11['flux_ivar_'+b] > 0)
            ls_dr11[b+'mag'][~m] = -999.0


        # NO DEIMOS SOURCES THIS FAINT, CUT TO REDUCE MIS-MATCHING
        ls_dr11 = ls_dr11[ls_dr11['rmag'] < 25]
        ls_dr11 = ls_dr11[ls_dr11['imag'] < 25]


        # CORRECT BASS MAGNITUDES FOR NORTHERN FIELDS -- CARRIED OVER
        # UNCHANGED FROM THE DR10 BRANCH. LIKELY A BASS-vs-DECam r-FILTER
        # BANDPASS/COLOR-TERM EFFECT RATHER THAN A CALIBRATION ARTIFACT
        # (BASS DR3 IS ITSELF CALIBRATED TO PS1 TO <5 mmag, Zou et al.
        # 2019, ApJS 245, 4 -- SO A RESIDUAL BASS/DECam MISMATCH REFLECTS
        # THE UNDERLYING INSTRUMENTS, NOT THE PIPELINE), AND CONFIRMED
        # (2026-08-24, M. Geha) TO BE UNCHANGED IN DR11.
        # NORTHERN (BASS+MzLS) IMAGING IS Dec >= 32.375 (Legacy Survey
        # north/south split); was Dec > 34, which missed CVn1 and Boo5
        # (2026-10-23).
        if np.median(ls_dr11['dec']) > LS_NORTH_DEC:
            m = (ls_dr11['gmag'] > 0) & (ls_dr11['rmag'] > 0)
            ls_dr11['rmag'][m] =  -0.0382 * (ls_dr11['gmag'][m] - ls_dr11['rmag'][m]) + 0.0108 + ls_dr11['rmag'][m]


        cls_dr11 = SkyCoord(ra=ls_dr11['ra']*u.degree, dec=ls_dr11['dec']*u.degree)
        cdeimos  = SkyCoord(ra=allspec['RA']*u.degree, dec=allspec['DEC']*u.degree)

        idx, d2d, d3d = cdeimos.match_to_catalog_sky(cls_dr11)
        foo = np.arange(0,np.size(idx),1)

        mt = foo[d2d < rad]
        print(np.size(mt))

        allspec['gmag_o'][mt] = ls_dr11['gmag'][idx[d2d < rad]]
        allspec['rmag_o'][mt] = ls_dr11['rmag'][idx[d2d < rad]]
        allspec['imag_o'][mt] = ls_dr11['imag'][idx[d2d < rad]]

        allspec['gmag_err'][mt] = legacy_mag_err(ls_dr11['flux_g'][idx[d2d < rad]] , ls_dr11['flux_ivar_g'][idx[d2d < rad]] )
        allspec['rmag_err'][mt] = legacy_mag_err(ls_dr11['flux_r'][idx[d2d < rad]] , ls_dr11['flux_ivar_r'][idx[d2d < rad]] )
        allspec['imag_err'][mt] = legacy_mag_err(ls_dr11['flux_i'][idx[d2d < rad]] , ls_dr11['flux_ivar_i'][idx[d2d < rad]] )
        for b in 'gri':
            allspec[b+'mag_err'][mt[allspec[b+'mag_o'][mt] < 0]] = -999.0

        allspec['phot_source'][mt] = 'ls_dr11'
        allspec['phot_type'][mt] = ls_dr11['type'][idx[d2d < rad]]




        # PS1_DR2 STACK GAP-FILLER (2026-09-01, M. Geha): ls_dr11-primary
        # objects previously had no fallback at all. Checked across all 85
        # ls_dr11-primary objects: SDSS has zero local files on this branch
        # (not worth adding), but PS1_DR2 recovers a real fraction of
        # missing stars for ~11 objects (And28 98%, Leo1/N6229/Pal14 100%,
        # And29 94%, And13 85%, Seg1 89%, UMi 50%, Pal13 41%, Boo3 21%,
        # Dra 16% of their missing stars), negligible for the rest. File-
        # existence gated, "still missing" gated (only fills stars DR11
        # above didn't already match), no error cut (same reasoning as
        # every other gap-filler in this cascade -- see the pandas-branch
        # SDSS comment for the general argument). See
        # research_log_2026-09-01.html.
        allspec = ps1_stack_match(obj, allspec, rad, only_missing=True)


    #####################
    ### MUNOZ -- COMPLETE UNPUBLISHED CATALOGS
    #
    # TRANSFORM CHECKED AGAINST REAL DR11, KEPT UNCHANGED (2026-09-04,
    # M. Geha): investigated whether Munoz g,r needs its own DR11 fit
    # (like PANDAS/PS1 got) rather than being treated as SDSS-native.
    # Cross-matched raw Munoz photometry directly against real local DR11
    # overlap -- first for the 3 objects actually on this branch (N2419,
    # N7006, W1; 33k pairs), then for 22 Type=='G' dwarf-galaxy fields
    # with both datasets on disk regardless of their assigned Phot source
    # (900k+ pairs), to separate a genuine calibration issue from GC-
    # crowding. Found large (0.25-1.5 mag), highly object-dependent
    # scatter with essentially no color term and no bias vs E(B-V) --
    # i.e. not a missed color/extinction term, and not resolved by
    # restricting to sparse galaxy fields. Tried a DAOPHOT chi/sharp
    # quality cut (the final 2 columns of these .phot files): chi is not
    # on a common scale across objects (N2419: 100% of stars pass
    # chi<=0.5; N7006/W1: 0% pass, chi floor ~0.7-0.9 there) -- a
    # per-object RELATIVE cut (chi/sharp percentile matched to the
    # well-behaved For/Scl fields) still left scatter large and
    # inconsistent object-to-object (0.25-1.49 mag std), so this isn't a
    # quality-flag problem either. No refit attempt improved on the
    # existing SDSS-treated-as-native transform below -- kept as-is.
    # Also NOT added as a general backfill/gap-filler for other objects'
    # missing stars (quantified at ~275 stars, position-match only, after
    # the Gaia gap-filler) given this unresolved calibration concern. See
    # feh_cat_calib/plots/munoz_dr11_transform_fit*.png and
    # ResearchLogs/DEIMOS_photometry_matching.html.
    if obj['Phot'] == 'munozf':

        file = DEIMOS_RAW + '/Photometry/munoz_full/final_'+obj['Name2']+'.phot'

        munozf = ascii.read(file)
        munozf.rename_column('col2', 'RA')
        munozf.rename_column('col3', 'DEC')
        munozf.rename_column('col4', 'g')
        munozf.rename_column('col5', 'gerr')
        munozf.rename_column('col6', 'r')
        munozf.rename_column('col7', 'rerr')

        
        if (obj['Name2'] == 'Eri') | (obj['Name2'] == 'K2')| (obj['Name2'] == 'Leo2')| \
           (obj['Name2'] == 'Seg2') | (obj['Name2'] == 'N2419')| (obj['Name2'] == 'Pal2'):
            munozf['RA'] *= 15.
        
        munozf  = munozf[munozf['r'] < 25.0]
        cmunf   = SkyCoord(ra=munozf['RA']*u.degree, dec=munozf['DEC']*u.degree) 
        cdeimos = SkyCoord(ra=allspec['RA']*u.degree, dec=allspec['DEC']*u.degree) 
 
         # ADDING SYSTEMATIC MAG ERROR
        munozf['rerr'] = np.sqrt(munozf['rerr']**2 + 0.02**2)
        munozf['gerr'] = np.sqrt(munozf['gerr']**2 + 0.02**2)

        idx, d2d, d3d = cdeimos.match_to_catalog_sky(cmunf)
        foo = np.arange(0,np.size(idx),1)

        # Get SDSS-native Ar/Ag, deredden BEFORE transform to DECaLS
        allspec, Ar, Ag, Ai = get_ebv(allspec, sdss=1)
        mt = foo[d2d < rad]

        # TRANSFORM SDSS TO DECam (input already dereddened in native system).
        # Borrow real SDSS DR14 i where this field/star has it, and use the
        # full g,r,i DES transform there; fall back to the (g-r)+0.25 proxy
        # (Dey+2019) transform where no independent i is available.
        r_sdss = munozf['r'][idx[d2d < rad]] - Ar[mt]
        g_sdss = munozf['g'][idx[d2d < rad]] - Ag[mt]
        i_sdss, i_sdss_err = borrow_sdss_i(allspec['RA'][mt], allspec['DEC'][mt], Ai[mt], obj['Name2'])
        has_i = np.isfinite(i_sdss)

        g_decals = np.zeros(len(mt))
        r_decals = np.zeros(len(mt))
        if np.any(has_i):
            g_decals[has_i], r_decals[has_i], i_decam = transform_sdss2decam_des(g_sdss[has_i], r_sdss[has_i], i_sdss[has_i])
            allspec['imag_o'][mt[has_i]]   = i_decam
            allspec['imag_err'][mt[has_i]] = i_sdss_err[has_i]
        if np.any(~has_i):
            g_decals[~has_i], r_decals[~has_i] = transform_sdss2decals(g_sdss[~has_i], r_sdss[~has_i])

        allspec['rmag_o'][mt]   = r_decals
        allspec['gmag_o'][mt]   = g_decals
        allspec['rmag_err'][mt] = munozf['rerr'][idx[d2d < rad]]
        allspec['gmag_err'][mt] = munozf['gerr'][idx[d2d < rad]]

        allspec['phot_source'][mt] = 'munozf'




     
    #####################
    ### GC SDSS PHOTOMETRY
    # http://classic.sdss.org/dr7/products/value_added/anjohnson08_clusterphotometry.html
    if obj['Phot'] == 'sdss_gc':

        file = DEIMOS_RAW + '/Photometry/sdss_gc/sdss_gc_'+obj['Name2']+'.phot'
        sdss = ascii.read(file)
        
        sdss.rename_column('col5', 'RA')
        sdss.rename_column('col6', 'DEC')
        sdss.rename_column('col16', 'gmag')
        sdss.rename_column('col17', 'gmag_err')
        sdss.rename_column('col23', 'rmag')
        sdss.rename_column('col24', 'rmag_err')
        sdss.rename_column('col30', 'imag')
        sdss.rename_column('col31', 'imag_err')




        csdss   = SkyCoord(ra=sdss['RA']*u.degree, dec=sdss['DEC']*u.degree)
        cdeimos = SkyCoord(ra=allspec['RA']*u.degree, dec=allspec['DEC']*u.degree)

        idx, d2d, d3d = cdeimos.match_to_catalog_sky(csdss)
        foo = np.arange(0,np.size(idx),1)
        mt = foo[d2d < rad]

        # Get SDSS-native Ar/Ag/Ai, deredden BEFORE transform to DECam
        allspec, Ar, Ag, Ai = get_ebv(allspec, sdss=1)

        r_sdss = sdss['rmag'][idx[d2d < rad]] - Ar[mt]
        g_sdss = sdss['gmag'][idx[d2d < rad]] - Ag[mt]
        i_sdss = sdss['imag'][idx[d2d < rad]] - Ai[mt]

        g_decam, r_decam, i_decam = transform_sdss2decam_des(g_sdss, r_sdss, i_sdss)
        allspec['rmag_o'][mt] =  r_decam
        allspec['gmag_o'][mt] =  g_decam
        allspec['imag_o'][mt] =  i_decam
        allspec['rmag_err'][mt] = sdss['rmag_err'][idx[d2d < rad]]
        allspec['gmag_err'][mt] = sdss['gmag_err'][idx[d2d < rad]]
        allspec['imag_err'][mt] = sdss['imag_err'][idx[d2d < rad]]

        # FIX NULLS
        mr = (allspec['rmag_err'] > 9.0) | (allspec['rmag_o'] > 100)
        mg = (allspec['gmag_err'] > 9.0) | (allspec['gmag_o'] > 100)
        mi = (allspec['imag_err'] > 9.0) | (allspec['imag_o'] > 100)
        allspec['rmag_err'][mr] = -999.0
        allspec['gmag_err'][mg] = -999.0
        allspec['imag_err'][mi] = -999.0

        allspec['phot_source'][mt] = 'sdss_gc'

        # PS1_DR2 STACK BACKFILL (2026-09-02, M. Geha): sdss_gc-primary
        # objects previously had no fallback at all. File-existence gated,
        # "still missing" gated (only fills stars sdss_gc above didn't
        # already match, so it can never clobber a real sdss_gc match), no
        # error cut -- same reasoning as every other gap-filler in this
        # cascade. Checked across the 3 live sdss_gc objects before adding
        # this: N6205 1/1, N6838 29/42, Pal5 95/213 (at a 30' pull radius --
        # Pal5's own target list runs out to 54' for its tidal-stream
        # follow-up, so a wider local PanS1_Pal5.csv pull would recover
        # more of the rest; not done here). See research_log_2026-09-02.html.
        allspec = ps1_stack_match(obj, allspec, rad, only_missing=True)


    #####################
    ### DECAPS
    if obj['Phot'] == 'decaps':
        file = DEIMOS_RAW + '/Photometry/decaps/decaps_'+obj['Name2']+'.csv'
        decaps = Table.read(file)
        
        
        cls_dr10= SkyCoord(ra=decaps['ra_ok']*u.degree, dec=decaps['dec_ok']*u.degree) 
        cdeimos = SkyCoord(ra=allspec['RA']*u.degree, dec=allspec['DEC']*u.degree) 

        # REPLACE INF VALUES
        m = np.isfinite(decaps['mean_mag_g'])
        decaps['mean_mag_g'][~m] = -999
        m = np.isfinite(decaps['mean_mag_r'])
        decaps['mean_mag_r'][~m] = -999
        m = np.isfinite(decaps['mean_mag_i'])
        decaps['mean_mag_i'][~m] = -999

        idx, d2d, d3d = cdeimos.match_to_catalog_sky(cls_dr10)
        foo = np.arange(0,np.size(idx),1)

        allspec, Ar, Ag, Ai = get_ebv(allspec)

        mt = foo[d2d < rad]
        allspec['rmag_o'][mt] = decaps['mean_mag_r'][idx[d2d < rad]] - Ar[mt]
        allspec['gmag_o'][mt] = decaps['mean_mag_g'][idx[d2d < rad]] - Ag[mt]
        # i-band added 2026-09-02 (M. Geha): decaps_dr2.object has mean_mag_i
        # (confirmed present in the locally downloaded files, see the
        # Photometry/decaps/readme download query), but it was never read or
        # matched here -- decaps-sourced stars had no imag_o at all.
        allspec['imag_o'][mt] = decaps['mean_mag_i'][idx[d2d < rad]] - Ai[mt]
        allspec['rmag_err'][mt] = 0.1
        allspec['gmag_err'][mt] = 0.1
        # No per-star mag error was downloaded for any band (see readme) --
        # 0.1 mag placeholder, same convention already used for g/r above.
        allspec['imag_err'][mt] = 0.1

        allspec['phot_source'][mt] = 'decaps'

        # PS1_DR2 STACK BACKFILL (2026-09-02, M. Geha): decaps-primary
        # objects previously had no fallback at all. File-existence gated,
        # "still missing" gated (only fills stars decaps above didn't
        # already match, so it can never clobber a real decaps match), no
        # error cut -- same reasoning as every other gap-filler in this
        # cascade (a gap-filler can only ever help stars nothing else
        # caught, so a tight error cut only costs completeness for free).
        # See research_log_2026-09-02.html.
        allspec = ps1_stack_match(obj, allspec, rad, only_missing=True)

        allspec['phot_source'][mt] = 'decaps'


 #####################
    ## PANSTARRS DR2
    #  https://catalogs.mast.stsci.edu/
    if obj['Phot'] == 'PanS1':
        # PS1 DR2 STACK PRIMARY: same rule as every PS1 gap-filler (2026-10-23;
        # was raMean/decMean, no primaryDetection cut, g,r err < 0.5, 2.25",
        # tag 'PanS'). See ps1_stack_match().
        allspec = ps1_stack_match(obj, allspec, rad, only_missing=False)
        cdeimos = SkyCoord(ra=allspec['RA']*u.degree, dec=allspec['DEC']*u.degree)

        # SDSS DR14 GAP-FILLER (2026-09-01, M. Geha): PanS1-primary objects
        # previously had no fallback at all -- found via And7, where 134/309
        # good stars had no PS1 match, and a direct check showed 71/134
        # (53%) have a real SDSS counterpart within 1.25" that was simply
        # never tried. File-existence gated, "still missing" gated (only
        # fills stars PS1 above didn't already match), no error cut (same
        # reasoning as the pandas-branch SDSS gap-filler -- see there): a
        # gap-filler can only ever help stars nothing else caught, so a
        # tight error cut only costs completeness for free. Same real-data
        # + mag<28 sanity checks as everywhere else this cascade touches
        # SDSS. See research_log_2026-09-01.html.
        sdss_file = DEIMOS_RAW + '/Photometry/sdss_dr14/sdss_dr14_'+obj['Name2']+'.fits'
        if _has_data(sdss_file):
            sdss = Table.read(sdss_file)
            sdss = sdss[(sdss['g'] > 0) & (sdss['r'] > 0) & (sdss['i'] > 0) &
                        (sdss['g'] < 28) & (sdss['r'] < 28) & (sdss['i'] < 28)]

            # FIX 2026-09-01 (M. Geha): was dereddening with get_ebv(allspec)
            # (DECam-native) and skipping transform_sdss2decam_des entirely --
            # same bug as the primary sdss_dr14 branch and the pandas-branch
            # gap-filler (see there), found via And10.
            allspec, Ar_sd, Ag_sd, Ai_sd = get_ebv(allspec, sdss=1)
            csdss = SkyCoord(ra=sdss['ra']*u.degree, dec=sdss['dec']*u.degree)
            idx_sd, d2d_sd, d3d_sd = cdeimos.match_to_catalog_sky(csdss)
            foo_sd = np.arange(0, np.size(idx_sd), 1)

            still_missing = (allspec['gmag_o'] < 0)  # no g yet (2026-10-24; was no g and no i)
            dcut_sd = (d2d_sd < rad) & still_missing
            mt_sd = foo_sd[dcut_sd]

            if len(mt_sd) > 0:
                g_sdss_dered = sdss['g'][idx_sd[dcut_sd]] - Ag_sd[mt_sd]
                r_sdss_dered = sdss['r'][idx_sd[dcut_sd]] - Ar_sd[mt_sd]
                i_sdss_dered = sdss['i'][idx_sd[dcut_sd]] - Ai_sd[mt_sd]
                g_decam, r_decam, i_decam = transform_sdss2decam_des(g_sdss_dered, r_sdss_dered, i_sdss_dered)
                allspec['imag_o'][mt_sd] = i_decam
                allspec['rmag_o'][mt_sd] = r_decam
                allspec['gmag_o'][mt_sd] = g_decam
                allspec['imag_err'][mt_sd] = sdss['err_i'][idx_sd[dcut_sd]]
                allspec['rmag_err'][mt_sd] = sdss['err_r'][idx_sd[dcut_sd]]
                allspec['gmag_err'][mt_sd] = sdss['err_g'][idx_sd[dcut_sd]]
                allspec['phot_source'][mt_sd] = 'sdss'

    
    if obj['Phot'] == 'sdss_dr14':
        
            file  =  DEIMOS_RAW + '/Photometry/sdss_dr14/sdss_dr14_'+obj['Name2']+'.fits'
            sdss  = Table.read(file)
            # Real-data check added 2026-08-31 (M. Geha): SDSS's own missing-data
            # sentinel is -9999 for both a band's magnitude AND its error, so
            # err_g<0.4 alone let sentinel rows through (-9999 < 0.4 is True) --
            # found via And16, a star with real r,i but g=err_g=-9999 propagating
            # into a g~-9000 mag after the color transform. Also added a mag<28
            # sanity cap: a band can carry a real, reasonable-looking error yet
            # still be a spurious, physically implausible measurement -- found
            # via And2, g=30.70 alongside real r=18.86, i=16.69 for the same
            # star, err_g=0.310 giving no other sign anything was wrong. Applies
            # to i too (used below but wasn't previously checked at all). See
            # feh_cat_calib/research_log_2026-08-31.html.
            m=(sdss['g'] > 0) & (sdss['r'] > 0) & (sdss['i'] > 0) & \
              (sdss['g'] < 28) & (sdss['r'] < 28) & (sdss['i'] < 28) & \
              (sdss['err_g'] < 0.4) & (sdss['err_r'] < 0.4)
            sdss=sdss[m]
            # FIX 2026-09-01 (M. Geha): this branch was dereddening with
            # get_ebv(allspec) -- DECam-native coefficients, the default --
            # and never calling transform_sdss2decam_des at all, so raw SDSS
            # ugriz mags (minus the wrong extinction) were being stored
            # directly as if already on the DR11 system. Found via And10's
            # CMD looking noisier/fewer members than the 20260706 baseline;
            # confirmed a real 0.09-0.27 mag systematic error per band on
            # And10's 3 sdss-sourced stars. Every other SDSS-handling branch
            # in this file (sdss_gc, munozf) already deredden
            # SDSS-native (sdss=1) and apply this transform -- this one just
            # never did. See research_log_2026-09-01.html.
            allspec, Ar, Ag, Ai = get_ebv(allspec, sdss=1)


            cdeimos = SkyCoord(ra=allspec['RA']*u.degree, dec=allspec['DEC']*u.degree)
            csdss = SkyCoord(ra=sdss['ra']*u.degree, dec=sdss['dec']*u.degree)
            idx, d2d, d3d = cdeimos.match_to_catalog_sky(csdss)
            foo = np.arange(0,np.size(idx),1)


            mt = foo[d2d < rad]
            g_sdss_dered = sdss['g'][idx[d2d < rad]] - Ag[mt]
            r_sdss_dered = sdss['r'][idx[d2d < rad]] - Ar[mt]
            i_sdss_dered = sdss['i'][idx[d2d < rad]] - Ai[mt]
            g_decam, r_decam, i_decam = transform_sdss2decam_des(g_sdss_dered, r_sdss_dered, i_sdss_dered)
            allspec['imag_o'][mt] = i_decam
            allspec['rmag_o'][mt] = r_decam
            allspec['gmag_o'][mt] = g_decam
            allspec['imag_err'][mt] = sdss['err_i'][idx[d2d < rad]]
            allspec['rmag_err'][mt] = sdss['err_r'][idx[d2d < rad]]
            allspec['gmag_err'][mt] = sdss['err_g'][idx[d2d < rad]]
            allspec['phot_source'][mt] = 'sdss'


    if obj['Phot'] == 'pandas':

        # GET reddening 
        allspec, Ar, Ag, Ai = get_ebv(allspec)


        # FLOW-DOWN GAP-FILLERS (2026-09-01, M. Geha): PS1_DR2 Stack, then
        # SDSS DR14, tried UNCONDITIONALLY (file-existence gated, not gated
        # on the Phot2 sheet field -- Phot2 was never reliably set to the
        # new PS1_DR2 Stack source) for any star not yet matched to
        # anything ("still missing" = no g AND no i), so a later stage
        # can never clobber an earlier stage's real match. This replaces
        # the old single-Phot2-branch selector (SDSS *or* the old
        # Mean-based PanS, whichever the sheet said) with the full
        # precedence chain validated across 26/27 PAndAS-primary M31
        # objects (92.2% coverage): PAndAS (below, unconditional override,
        # always wins) -> PS1_DR2 Stack -> SDSS DR14 -> DR11 g,r-only
        # (after the PAndAS override, see below). No error cut on either
        # gap-filler stage -- see the sdss_dr14 gap-filler comment
        # history below and research_log_2026-08-31.html.
        allspec = ps1_stack_match(obj, allspec, rad, only_missing=True)

        sdss_file = DEIMOS_RAW + '/Photometry/sdss_dr14/sdss_dr14_'+obj['Name2']+'.fits'
        if _has_data(sdss_file):
            sdss  = Table.read(sdss_file)
            # No err_g/err_r quality cut here (removed 2026-08-31, M. Geha) -- this
            # branch only ever fills in gaps ahead of the unconditional PAndAS
            # override below, so a match here only survives into the final catalog
            # for stars nothing else already matched. The cut was found to
            # produce real false negatives (e.g. And5's star 1860: a real SDSS
            # counterpart at 0.28" dropped for err_g=0.545 despite err_r=0.138 being
            # fine) -- see feh_cat_calib/research_log_2026-08-31.html. The
            # obj['Phot']=='sdss_dr14' branch above (SDSS as the *primary* source,
            # not a gap-filler) intentionally keeps its own cut.
            #
            # Still require real g,r,i (not SDSS's own -9999 missing-data sentinel,
            # which is a different thing from a *noisy* measurement) -- found via
            # And16: a star with real r,i but g=err_g=-9999 slipped through even
            # the old err_g<0.4 cut (-9999 < 0.4 is True) and propagated into a
            # g~-9000 mag after the color transform. Also a mag<28 sanity cap
            # (found via And2, g=30.70 with real, reasonable-looking err_g=0.310
            # alongside real r=18.86, i=16.69 for the same star -- a spurious
            # measurement an error cut alone can't catch).
            sdss = sdss[(sdss['g'] > 0) & (sdss['r'] > 0) & (sdss['i'] > 0) &
                        (sdss['g'] < 28) & (sdss['r'] < 28) & (sdss['i'] < 28)]

            cdeimos = SkyCoord(ra=allspec['RA']*u.degree, dec=allspec['DEC']*u.degree)
            csdss = SkyCoord(ra=sdss['ra']*u.degree, dec=sdss['dec']*u.degree)
            idx, d2d, d3d = cdeimos.match_to_catalog_sky(csdss)
            foo = np.arange(0,np.size(idx),1)

            still_missing = (allspec['gmag_o'] < 0)  # no g yet (2026-10-24; was no g and no i)
            dcut = (d2d < rad) & still_missing
            mt = foo[dcut]

            if len(mt) > 0:
                # FIX 2026-09-01 (M. Geha): was dereddening with the DECam-
                # native Ar/Ag/Ai from this branch's top-level get_ebv(allspec)
                # call and skipping transform_sdss2decam_des entirely -- same
                # bug as the primary sdss_dr14 branch (see there), found via
                # And10. SDSS-native extinction computed separately here (as
                # Ar_sd/Ag_sd/Ai_sd) so it doesn't clobber the DECam-native
                # Ar/Ag/Ai this branch's later PAndAS-override stage relies on.
                allspec, Ar_sd, Ag_sd, Ai_sd = get_ebv(allspec, sdss=1)
                g_sdss_dered = sdss['g'][idx[dcut]] - Ag_sd[mt]
                r_sdss_dered = sdss['r'][idx[dcut]] - Ar_sd[mt]
                i_sdss_dered = sdss['i'][idx[dcut]] - Ai_sd[mt]
                g_decam, r_decam, i_decam = transform_sdss2decam_des(g_sdss_dered, r_sdss_dered, i_sdss_dered)
                allspec['imag_o'][mt] = i_decam
                allspec['rmag_o'][mt] = r_decam
                allspec['gmag_o'][mt] = g_decam
                allspec['imag_err'][mt] = sdss['err_i'][idx[dcut]]
                allspec['rmag_err'][mt] = sdss['err_r'][idx[dcut]]
                allspec['gmag_err'][mt] = sdss['err_g'][idx[dcut]]
                allspec['phot_source'][mt] = 'sdss'

        allspec, Ar, Ag, Ai = get_ebv(allspec,pandas=1)


        # OVERRIDE WITH PANDAS:   g and i-band photometry
        file = DEIMOS_RAW + '/Photometry/PANDAS/PANDAS_'+obj['Name2']+'.csv'
        pandas = ascii.read(file)
        pandas.rename_column('g', 'gmag')
        pandas.rename_column('i', 'imag')        
        pandas.rename_column('dg', 'gmag_err')
        pandas.rename_column('di', 'imag_err')

        # Real-data + mag<28 sanity cap, 2026-08-31 (M. Geha) -- same reasoning
        # as the SDSS/PS1 branches above (see there): a sentinel or spurious
        # value can carry a normal-looking error and slip past an error-only
        # cut. Applied here too per instruction, even though PANDAS itself
        # wasn't the source of either bug found today.
        pandas = pandas[(pandas['gmag'] > 0) & (pandas['gmag'] < 28) &
                         (pandas['imag'] > 0) & (pandas['imag'] < 28)]

        cpandas = SkyCoord(ra=pandas['RA']*u.degree, dec=pandas['Dec']*u.degree)
        cdeimos = SkyCoord(ra=allspec['RA']*u.degree, dec=allspec['DEC']*u.degree) 
        idx, d2d, d3d = cdeimos.match_to_catalog_sky(cpandas)  
        foo = np.arange(0,np.size(idx),1)

        mt = foo[d2d < rad]

        # Deredden natively, then apply our own g,i fits (2026-08-25,
        # research_log_2026-08-25.html): g needs only a flat zero-point
        # offset (a fitted color term made things worse); i has a real
        # cubic color term, fit against SDSS-transformed-to-DR11 i since
        # DR11 has no real i coverage in the PANDAS (M31/M33) footprint.
        g_pandas_dered = pandas['gmag'][idx[d2d < rad]] - Ag[mt]
        i_pandas_dered = pandas['imag'][idx[d2d < rad]] - Ai[mt]
        gi_pandas = g_pandas_dered - i_pandas_dered

        allspec['gmag_o'][mt] = g_pandas_dered + 0.023
        allspec['imag_o'][mt] = i_pandas_dered - (0.00797 - 0.02110*gi_pandas - 0.00936*gi_pandas**2 - 0.00589*gi_pandas**3)
        allspec['imag_err'][mt] = np.sqrt(pandas['imag_err'][idx[d2d < rad]]**2 + 0.05**2)
        allspec['gmag_err'][mt] = np.sqrt(pandas['gmag_err'][idx[d2d < rad]]**2 + 0.05**2)
        allspec['phot_source'][mt] = 'pandas'

        # PANDAS has no r-band; borrow real r from DR11 (preferred) or
        # SDSS DR14 (fallback) where available -- see borrow_r_for_pandas.
        # Leaves rmag_o at its default/missing value otherwise, rather
        # than the previous crude r = i + 0.3 placeholder.
        r_borrowed, r_borrowed_err = borrow_r_for_pandas(allspec['RA'][mt], allspec['DEC'][mt], obj['Name2'])
        has_r = np.isfinite(r_borrowed)
        allspec['rmag_o'][mt[has_r]] = r_borrowed[has_r]
        allspec['rmag_err'][mt[has_r]] = r_borrowed_err[has_r]

        # FINAL FLOW-DOWN STAGE: DR11 g,r-only gap-filler (2026-09-01,
        # M. Geha) for any star STILL missing after PAndAS (i.e. PAndAS,
        # PS1_DR2, and SDSS above all missed it). DR11's own dered_mag_i
        # is +inf for every row in every M31-region local file checked
        # (0/3,004-32,154 finite across the 6 objects with real local DR11
        # coverage) -- M31's declination is covered only by the BASS+MzLS
        # (northern) component of the Legacy Survey, which has no i-band
        # filter at all, so a DR11 CMD point is structurally impossible
        # here. Real g,r are still usable (g for the S/N-vs-mag diagnostic;
        # r gets the same BASS correction as the ls_dr11-primary branch
        # above for northern Dec>32.375 fields). Recovered 3/8613 stars in the
        # 2026-08-31 flow-down validation (2 And14, 1 And22) -- small, but
        # real. See research_log_2026-08-31.html.
        dr11_file = DEIMOS_RAW + '/Photometry/legacy_DR11/ls_dr11_'+obj['Name2']+'.csv'
        if _has_data(dr11_file):
            dr11 = ascii.read(dr11_file)
            if len(dr11) > 0:
                gfin = np.isfinite(dr11['dered_mag_g'])
                rfin = np.isfinite(dr11['dered_mag_r'])
                mgr = gfin & rfin & (dr11['dered_mag_g'] > 0) & (dr11['dered_mag_r'] > 0) & \
                      (dr11['dered_mag_g'] < 28) & (dr11['dered_mag_r'] < 28)
                dr11 = dr11[mgr]

            if len(dr11) > 0:
                cdr11   = SkyCoord(ra=dr11['ra']*u.degree, dec=dr11['dec']*u.degree)
                cdeimos = SkyCoord(ra=allspec['RA']*u.degree, dec=allspec['DEC']*u.degree)
                idx, d2d, d3d = cdeimos.match_to_catalog_sky(cdr11)
                foo = np.arange(0, np.size(idx), 1)

                still_missing = (allspec['gmag_o'] < 0)  # no g yet (2026-10-24; was no g and no i)
                dcut = (d2d < rad) & still_missing
                mt_dr11 = foo[dcut]

                if len(mt_dr11) > 0:
                    g_dr11 = np.asarray(dr11['dered_mag_g'][idx[dcut]], dtype=float)
                    r_dr11 = np.asarray(dr11['dered_mag_r'][idx[dcut]], dtype=float)
                    if np.median(allspec['DEC'][mt_dr11]) > LS_NORTH_DEC:
                        gr = g_dr11 - r_dr11
                        r_dr11 = -0.0382 * gr + 0.0108 + r_dr11

                    allspec['gmag_o'][mt_dr11] = g_dr11
                    allspec['rmag_o'][mt_dr11] = r_dr11
                    allspec['gmag_err'][mt_dr11] = legacy_mag_err(dr11['flux_g'][idx[dcut]], dr11['flux_ivar_g'][idx[dcut]])
                    allspec['rmag_err'][mt_dr11] = legacy_mag_err(dr11['flux_r'][idx[dcut]], dr11['flux_ivar_r'][idx[dcut]])
                    allspec['phot_source'][mt_dr11] = 'ls_dr11'


    #####################
    ## GAIA DR3 GAP-FILLER, LAST RESORT (2026-09-04, M. Geha; gate
    #  loosened 2026-09-10, M. Geha): runs unconditionally regardless of
    #  obj['Phot'] -- it's the final stage for any star still missing
    #  EITHER band (g and/or i) after its own primary source's full
    #  fallback chain has already run. Originally gated on "no g AND no
    #  i" (completely unmatched) like every gap-filler above; loosened
    #  here to also catch a real, previously-missed case (N5824: real i,
    #  no g, from a genuine DR11 imaging gap -- see status.md 2026-09-05
    #  finding, and the 2 And1 stars 2026-09-10 that were 1.25"+epsilon
    #  from a good Gaia match under the old full-match-only gate's
    #  otherwise-identical radius). Per-band fill: only the specific
    #  band(s) actually missing for a star get overwritten, never
    #  clobbering real photometry the primary source already found.
    #  phot_source is only retagged 'gaiafit' for stars with NO
    #  photometry at all beforehand; a star that already had a real
    #  primary-source match (e.g. 'ls_dr11') and just got one missing
    #  band filled in keeps its original phot_source, since most of its
    #  photometry is still from that source.
    #  Quality cuts (RUWE<1.4, Riello et al. 2021 BP/RP flux-excess) and
    #  match radius match feh_cat_calib/scripts/apply_gaia_transform.py,
    #  which validated this same recipe for M32/IC10 (run separately, not
    #  through combine_masks()) before it was generalized here. A quick
    #  database-wide check (2026-09-04, full-match-only gate) found
    #  ~1,046 additional stars across 25 other objects would gain
    #  photometry this way -- Sgr/N6715 (431, but these are the same 5
    #  masks under two object names, so really one system), Ter5 (177),
    #  UMi (118), Sext (107), Dra (74), Boo3 (66), with a long tail of
    #  1-16 stars each elsewhere. See ResearchLogs/DEIMOS_photometry_matching.html.
    #  2026-12-07 (M. Geha): Gaia DR3 -> DR4. Dereddening with the Gaia DR4 colour-
    #  dependent extinction law (deredden_gaia) instead of constant coefficients; new
    #  spline transform (transform_gaia2decals). (BP-RP)0 0.5-2.4: errors 0.049/0.027/
    #  0.032 mag, phot_source 'gaiafit'. 0.0-0.5 and 2.4-3.0: linear extrapolation,
    #  errors 0.191/0.134/0.218, phot_source 'gaiafit_extrap'. Outside 0.0-3.0, or
    #  E(B-V)_SFD > GAIA_FILL_EBV_MAX: no fill. DR4 has no phot_bp_rp_excess_factor
    #  column; it is computed from the mean fluxes, C = (F_BP + F_RP)/F_G (identical to
    #  the DR3 column, from DR3 fluxes, for 99.75% of sources); the Riello limits are applied to
    #  C - GAIA_EXCESS_DR4_OFFSET. DR4 missing values are masked (0 when read without the mask).
    gaia_file = gaia_file_name(obj)
    if _has_data(gaia_file):
        gaia = Table.read(gaia_file)
        # MASKED (MISSING) PHOTOMETRY -> NaN EXPLICITLY, SO NO CUT DEPENDS ON THE MASK'S FILL VALUE
        for c in ['phot_g_mean_mag', 'phot_bp_mean_mag', 'phot_rp_mean_mag', 'phot_g_mean_flux',
                  'phot_bp_mean_flux', 'phot_rp_mean_flux', 'ruwe', 'phot_bp_rp_excess_factor']:
            if c in gaia.colnames:
                gaia[c] = np.ma.filled(np.ma.asarray(gaia[c], dtype=float), np.nan)
        good_g = np.isfinite(gaia['phot_g_mean_mag']) & np.isfinite(gaia['phot_bp_mean_mag']) \
                 & np.isfinite(gaia['phot_rp_mean_mag'])
        good_g &= (gaia['phot_g_mean_mag'] > 0) & (gaia['phot_bp_mean_mag'] > 0) & (gaia['phot_rp_mean_mag'] > 0)
        if 'phot_bp_rp_excess_factor' not in gaia.colnames and 'phot_g_mean_flux' in gaia.colnames:
            fg = np.asarray(gaia['phot_g_mean_flux'], float)
            gaia['phot_bp_rp_excess_factor'] = (np.asarray(gaia['phot_bp_mean_flux'], float)
                + np.asarray(gaia['phot_rp_mean_flux'], float)) / np.where(fg > 0, fg, np.nan)
        if 'ruwe' in gaia.colnames:
            good_g &= (gaia['ruwe'] < 1.4) | np.isnan(gaia['ruwe'])
        gaia = gaia[good_g]

        if len(gaia) > 0:
            cgaia   = SkyCoord(ra=gaia['ra']*u.degree, dec=gaia['dec']*u.degree)
            cdeimos = SkyCoord(ra=allspec['RA']*u.degree, dec=allspec['DEC']*u.degree)
            idx, d2d, d3d = cdeimos.match_to_catalog_sky(cgaia)
            foo = np.arange(0, np.size(idx), 1)

            missing_g = allspec['gmag_o'] < 0
            missing_i = allspec['imag_o'] < 0
            was_fully_missing = missing_g & missing_i
            # ONLY STARS WITH NO USABLE COLOUR (2026-10-24): g plus r or i, or r
            # plus i, counts as a colour (as dmost_membership.has_colour). Was
            # missing g or missing i, which would add a Gaia-estimated i (err
            # 0.22) to every northern DR11 g,r star once their missing i became
            # -999 instead of 0.0 -- a weaker g-i test that max(P_gr, P_gi)
            # would let override a real g-r rejection.
            hg_, hr_, hi_ = (allspec[b+'mag_o'] > 0 for b in 'gri')
            still_missing = ~((hg_ & (hr_ | hi_)) | (hr_ & hi_))
            dcut = (d2d < rad_gaia) & still_missing
            mt_gaia = foo[dcut]

            if len(mt_gaia) > 0:
                allspec, _, _, _ = get_ebv(allspec)   # ensures allspec['EBV'] is populated
                ebv = np.asarray(allspec['EBV'][mt_gaia])
                gm  = gaia[idx[dcut]]
                G0, bp_rp0 = deredden_gaia(gm['phot_g_mean_mag'], gm['phot_bp_mean_mag'],
                                           gm['phot_rp_mean_mag'], ebv)

                # Riello et al. (2021) BP/RP flux-excess quality cut (observed BP-RP)
                if 'phot_bp_rp_excess_factor' in gaia.colnames:
                    bp_rp  = np.asarray(gm['phot_bp_mean_mag'], float) - np.asarray(gm['phot_rp_mean_mag'], float)
                    excess = np.asarray(gm['phot_bp_rp_excess_factor'], float)
                    excess = excess - GAIA_EXCESS_DR4_OFFSET
                    good = (excess > 1.0 + 0.015*bp_rp**2) & (excess < 1.3 + 0.06*bp_rp**2)
                else:
                    good = np.ones(len(mt_gaia), dtype=bool)
                good &= (bp_rp0 >= GAIA2DECAM_EXTRAP[0]) & (bp_rp0 <= GAIA2DECAM_EXTRAP[1]) \
                        & (ebv <= GAIA_FILL_EBV_MAX)

                mt_gaia = mt_gaia[good]
                G0      = G0[good]
                bp_rp0  = bp_rp0[good]

                if len(mt_gaia) > 0:
                    mags = dict(zip('gri', transform_gaia2decals(G0, bp_rp0)))
                    extrap = (bp_rp0 < GAIA2DECAM_FILL[0]) | (bp_rp0 > GAIA2DECAM_FILL[1])

                    missing = {'g': missing_g, 'r': allspec['rmag_o'] < 0, 'i': missing_i}
                    for b in 'gri':
                        fill = missing[b][mt_gaia]
                        allspec[b+'mag_o'][mt_gaia[fill]] = mags[b][fill]
                        # No per-star flux error through this transform: the fit's
                        # clipped RMS (or the old large error when extrapolating).
                        allspec[b+'mag_err'][mt_gaia[fill]] = np.where(extrap[fill],
                            GAIA2DECAM_ERR_EXTRAP[b], GAIA2DECAM_ERR[b])

                    full = was_fully_missing[mt_gaia]
                    allspec['phot_source'][mt_gaia[full & ~extrap]] = 'gaiafit'
                    allspec['phot_source'][mt_gaia[full & extrap]]  = 'gaiafit_extrap'
                    print('GAIA FILL: {} stars ({} extrapolated)'.format(len(mt_gaia), np.sum(extrap)))


    # g WITH ERROR >= 1 mag COUNTS AS NO g (2026-10-24, M. Geha): the CMD
    # test already ignored such g (usable band = 0 < err < 1), giving those
    # stars a free CMD pass while m_nophot (g < 0) still counted them as
    # having photometry -- e.g. 10 And32 members never CMD-tested. Now they
    # are r,i (or r) only: no CMD test, no membership, M_V from r.
    m_bad_g = (allspec['gmag_o'] > 0) & (allspec['gmag_err'] >= 1)
    allspec['gmag_o'][m_bad_g]   = -999.
    allspec['gmag_err'][m_bad_g] = -999.

    # REMOVE SERENDIP STARS WITHOUT PHOTOMETRY IN ANY BAND (2026-08-25,
    # M. Geha -- was r-band only, which started dropping serendips that
    # have real g,i but no r now that PANDAS r-band is genuinely missing
    # for a fraction of stars rather than always filled with a placeholder)
    m_serendip_nophot =  (allspec['serendip'] == 1) &  (allspec['rmag_o'] < 0) & \
                          (allspec['gmag_o'] < 0) & (allspec['imag_o'] < 0)
    allspec           = allspec[~m_serendip_nophot]



    # DETERMINE MV AND CONVERT CAT -> FEH
    m_miss_star = (allspec['rmag_o'] < 0)  & (allspec['v_err'] > 0)
    print('PHOT: Matched {} stars, missing {} star targets'.format(np.sum(allspec['gmag_o'] > 0),np.sum(m_miss_star)))

    allspec = calc_rproj(allspec,obj)
    allspec = calc_MV_star(allspec,obj)
    allspec = CaT_to_FeH(allspec)


    return allspec

