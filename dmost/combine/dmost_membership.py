import numpy as np
import os
import matplotlib.pyplot as plt

from astropy.time import Time
from astropy.table import Table, Column
from astropy.io import ascii, fits
from astropy.coordinates import SkyCoord
from astropy import units as u


from astropy.table import vstack
from scipy.stats import norm
from astropy.stats import sigma_clip


import glob

from dmost.core import dmost_utils
from dmost.combine import dmost_vdisp

DEIMOS_RAW     = os.getenv('DEIMOS_RAW')



######################################################
def mg_wmean(x, x_err):
    """
    Return the weighted average and standard deviation.
    values, weights -- NumPy ndarrays with the same shape.
    """
    weights = 1./x_err
    avg     = np.average(x, weights=weights)
    var     = np.average((x-avg)**2, weights=weights)
    
    return (avg, np.sqrt(var))



######################################################
def plot_isochrone_parsec_decam(dist,feh):

    iso = ascii.read(DEIMOS_RAW+'/Photometry/isochrones/iso_decam_t12.dat',header_start=13)

    # FIND MATCHING [Fe/H]
    marg = np.argmin(np.abs(iso['MH'] - feh))
    m    = (iso['MH'] == iso['MH'][marg]) & (iso['rmag'] < 25)
    single_iso = iso[m]
    label = single_iso['label']

    
    m = single_iso['label'] < 4
    ms_rbg = single_iso[m]
    ms_rbg.sort('rmag')

    r_iso  = ms_rbg['rmag'] + 5.*np.log10(dist*1e3) - 5.  
    gr_iso = ms_rbg['gmag'] - ms_rbg['rmag']

    return r_iso,gr_iso

######################################################
def plot_isochrone_HB(dist):

    iso = Table.read(DEIMOS_RAW+'/Photometry/isochrones/M92_fiducial_HB.dat',format='ascii',guess=False)
    
    r_iso  = iso['rmag'] + 5.*np.log10(dist*1e3) - 5. 
    gr_iso = iso['gmr'] 
    
    return r_iso,gr_iso 


######################################################
def membership_CMD_v1(alldata,this_obj,cmd_min = 0.2):
    # PRE-2026-09-25 CMD MEMBERSHIP (single track, g-r only). Kept for reference.

    # GET ISOCHRONE PROPERTIES    
    dist= this_obj['Dist_kpc']
    feh = this_obj['feh_guess']

    # Larger CMD window for bright objects
    if (this_obj['MV'] < -9.0) & (this_obj['Type'] != 'GC'):
        cmd_min=0.3
        if (this_obj['MV'] < -10.0)& (this_obj['Type'] != 'GC') :
            cmd_min=0.35

    r,gr       = plot_isochrone_parsec_decam(dist,feh)
    r_hb,gr_hb = plot_isochrone_HB(dist)
       
    dmin, emin = [],[]
    for star in alldata:
        err = np.sqrt(star['gmag_err']**2 + star['rmag_err']**2)

        d  = (r - star['rmag_o'])**2 + (gr - (star['gmag_o'] - star['rmag_o']))**2
        d2 = (r_hb - star['rmag_o'])**2 + (gr_hb - (star['gmag_o'] - star['rmag_o']))**2

        tmp = np.min(d)
        tmp2=np.min(d2)        
        if tmp2 < tmp:
            tmp=tmp2

        dmin.append(np.sqrt(tmp))
        emin.append(err)
            
    #  CMD Prob PLUS PHOTOMETRIC ERROR
    texp     = np.array(dmin)**2 / (2*(np.array(emin)**2 + cmd_min**2))
    Pmem_cmd = np.exp(-1.*texp)
 
    # IF OBJECT HAS NO PHOTOMETRY, ALLOW IT TO CONINTUE
    # BUT WILL REMOVE THESE FROM PMEM_NOVAR
    m_nophot = (alldata['rmag_o'] <0) | (alldata['gmag_o'] <0)
    Pmem_cmd[m_nophot] = 1.

    return Pmem_cmd


######################################################
# CMD MEMBERSHIP (2026-09-25, M. Geha; developed in claude-projects/GMM, src/pgmm/cmd_band.py)
#  - Allowed region: 12 Gyr PARSEC tracks with [M/H] in feh_guess +/- 2 sigma_int, where
#    sigma_int is the error-deconvolved CaT [Fe/H] spread of kinematic-core stars
#    (|v-v_guess| < 1.5 s_guess, R < 2 r_eff, NaI ok, not HB). With < 8 such stars (or
#    sigma_int -> 0) the band is the single nearest track.
#  - g-r/r and g-i/i CMDs are evaluated separately. A star with both colours fails only if
#    it is outside both (P = max); with one colour, that filter alone; with neither, P = 1.
#  - Error: the (colour, mag) covariance, Var(c)=s1^2+s2^2, Var(m)=s2^2, Cov=-s2^2, projected
#    onto the offset from the nearest track point, added in quadrature to a floor:
#    0.2 mag with a measured spread; single track: 0.25 (0.3/0.35 for M_V < -9/-10 non-GCs
#    when no spread could be measured).
CMD_NSIG        = 2.0
CMD_FLOOR       = 0.2
CMD_FLOOR_NOSPR = 0.25
CMD_MIN_CORE    = 8

# BLUE BOUNDARY FOR GAS-RICH GALAXIES (2026-09-26, M. Geha)
# Kirby et al. 2017, ApJ 834, 9 (Sec. 2.2/3.3): 2 Gyr isochrone at the minimum [M/H] of the grid
# (PARSEC [M/H]=-2.2), RGB + AGB (labels 3,7,8), added to the allowed CMD region (P = max) with the
# same floor and error ellipse. Applied to systems with log M_HI > 0 in the Pace Local Volume
# Database (comb_all_supplement.csv, v1.1.1 + overrides; matched via feh_cat_calib/crosswalk.csv).
CMD_BLUE_ISO   = 'iso_decam_t2_mh-2.2.dat'
CMD_BLUE_LABELS = (3, 7, 8)
CMD_BLUE_MAGFAINT = 24.5
HI_SYSTEMS = {'N6822', 'WLM', 'IC1613', 'IC10', 'LeoA', 'Peg', 'Aqr', 'VV124', 'N205', 'LeoT', 'LGS3', 'N185'}

# OBJECT-SPECIFIC EXTRA CMD TRACKS (file, labels), added like the blue bound (2026-09-26, M. Geha).
# IC10: members are young supergiants/AGB (M_r -8 to -4 with E(B-V)=0.78); 50 and 100 Myr, [M/H]=-0.5,
# all phases 1-8.
CMD_EXTRA_TRACKS = {}   # IC10's 50+100 Myr tracks (iso_decam_t50-100myr_mh-0.5.dat) tried 2026-09-26, dropped

# OBJECTS WITH NO CMD FILTER (P_cmd = 1), compensated by a tighter PM cut (PM_TIGHT)
# IC10 (2026-09-26, M. Geha): members are young supergiants/AGB at b = -3 deg where the MW
# disk foreground overlaps them in the CMD; no isochrone region separates them.
CMD_SKIP = {'IC10'}
# r-i test (stars with r,i but no g) skipped: Ter5's E(B-V)~2.3 makes its dereddened,
# PS1->DECam-transformed r-i unreliable (the test rejected 84/105 such stars). These
# stars keep the untested pass Ter5 had before the r-i test (2026-10-24).
CMD_RI_SKIP = {'Ter5'}
# r-i cap for r,i-only stars: rejected if (r-i) - 2 sigma(r-i) > CMD_RI_MAX. Removes red
# outliers the wide-[M/H] band admits (metal-rich tracks reach r-i ~1-2.4 at the RGB tip).
# PARSEC 12 Gyr RGB at M_i = -2 has r-i <= 0.50 for [M/H] <= -0.3 and 0.66 at -0.1; brighter,
# redder tip stars almost always have g. (A per-object cap from stars with g failed: their
# r-i is unreliable where r is borrowed from a shallower catalog, e.g. PAndAS systems.)
CMD_RI_MAX = 0.7
# pm_min floor (mas/yr) with no radius/luminosity relaxation. IC10: 0.5 rejects 55/68 velocity-selected
# foreground stars with Gaia PMs (was 39) and 9/32 velocity-core stars (was 6).
PM_TIGHT = {'IC10': 0.5}


def cmd_extra_tracks(name):
    """[(file, labels), ...] added to the band for this object."""
    out = []
    if name in HI_SYSTEMS:
        out.append((CMD_BLUE_ISO, CMD_BLUE_LABELS))
    out += CMD_EXTRA_TRACKS.get(name, [])
    return out


def _cmd_core_feh_spread(alldata, this_obj):
    from scipy.optimize import minimize
    v    = np.asarray(alldata['v'], float)
    verr = np.asarray(alldata['v_err'], float)
    fe   = np.asarray(alldata['ew_feh'], float)
    fer  = np.asarray(alldata['ew_feh_err'], float)
    naI  = np.asarray(membership_NaI(alldata, this_obj), float)
    hb   = np.asarray(flag_HB_stars(alldata, this_obj))
    with np.errstate(invalid='ignore'):
        m = ((np.abs(v - this_obj['v_guess']) < 1.5*this_obj['s_guess']) &
             (np.asarray(alldata['rproj_arcm'], float) < 2*this_obj['r_eff_arcm']) &
             (naI > 0.5) & (verr > 0) & (verr < 15) & (fer > 0) & (fer < 1) & (hb != 1))
    if np.sum(m) < CMD_MIN_CORE:
        return np.nan
    x, e = fe[m], fer[m]
    def nll(p):
        s2 = np.exp(2*p[1]) + e**2
        return 0.5*np.sum(np.log(s2) + (x - p[0])**2/s2)
    res = minimize(nll, [np.median(x), np.log(0.3)], method='Nelder-Mead')
    return float(np.exp(res.x[1]))


def _cmd_band(this_obj):
    """([M/H] list, floor) for this object."""
    iso  = ascii.read(DEIMOS_RAW+'/Photometry/isochrones/iso_decam_t12.dat',header_start=13)
    grid = np.unique(iso['MH'])
    return grid, iso


def _cmd_gi_tracks(iso, grid, dist, mh_list):
    dmod = 5.*np.log10(dist*1e3) - 5.
    i_all, gi_all = [], []
    for mh in mh_list:
        s = (iso['MH'] == grid[np.argmin(np.abs(grid - mh))]) & np.isin(iso['label'], [1, 2, 3, 4]) & (iso['rmag'] < 25)
        i_all.append(np.asarray(iso['imag'][s]) + dmod)
        gi_all.append(np.asarray(iso['gmag'][s] - iso['imag'][s]))
    return np.concatenate(i_all), np.concatenate(gi_all)


def _cmd_blue_tracks(dist, fname=CMD_BLUE_ISO, labels=CMD_BLUE_LABELS):
    """(r, g-r, i, g-i) of an extra track (default: Kirby blue bound)."""
    iso  = ascii.read(DEIMOS_RAW+'/Photometry/isochrones/'+fname, header_start=13)
    dmod = 5.*np.log10(dist*1e3) - 5.
    s = (np.isin(iso['label'], labels) &
         ((np.asarray(iso['rmag']) + dmod < CMD_BLUE_MAGFAINT) | (np.asarray(iso['imag']) + dmod < CMD_BLUE_MAGFAINT)))
    return (np.asarray(iso['rmag'][s]) + dmod, np.asarray(iso['gmag'][s] - iso['rmag'][s]),
            np.asarray(iso['imag'][s]) + dmod, np.asarray(iso['gmag'][s] - iso['imag'][s]))


def _cmd_ri_tracks(iso, grid, dist, mh_list):
    """(i, r-i) of the band tracks -- same phases as _cmd_gi_tracks."""
    dmod = 5.*np.log10(dist*1e3) - 5.
    i_all, ri_all = [], []
    for mh in mh_list:
        s = (iso['MH'] == grid[np.argmin(np.abs(grid - mh))]) & np.isin(iso['label'], [1, 2, 3, 4]) & (iso['rmag'] < 25)
        i_all.append(np.asarray(iso['imag'][s]) + dmod)
        ri_all.append(np.asarray(iso['rmag'][s] - iso['imag'][s]))
    return np.concatenate(i_all), np.concatenate(ri_all)


def _cmd_blue_ri(dist, fname=CMD_BLUE_ISO, labels=CMD_BLUE_LABELS):
    """(i, r-i) of an extra track, same selection as _cmd_blue_tracks."""
    iso  = ascii.read(DEIMOS_RAW+'/Photometry/isochrones/'+fname, header_start=13)
    dmod = 5.*np.log10(dist*1e3) - 5.
    s = (np.isin(iso['label'], labels) &
         ((np.asarray(iso['rmag']) + dmod < CMD_BLUE_MAGFAINT) | (np.asarray(iso['imag']) + dmod < CMD_BLUE_MAGFAINT)))
    return np.asarray(iso['imag'][s]) + dmod, np.asarray(iso['rmag'][s] - iso['imag'][s])


def _cmd_gr_tracks(dist, mh_list):
    rs, grs = [], []
    for mh in mh_list:
        r, gr = plot_isochrone_parsec_decam(dist, mh)
        rs.append(np.asarray(r)); grs.append(np.asarray(gr))
    r_hb, gr_hb = plot_isochrone_HB(dist)
    rs.append(np.asarray(r_hb)); grs.append(np.asarray(gr_hb))
    return np.concatenate(rs), np.concatenate(grs)


def _cmd_prob(mag, color, e1, e2, mag_iso, col_iso, floor):
    dc  = color[:, None] - col_iso[None, :]
    dmg = mag[:, None] - mag_iso[None, :]
    k   = np.argmin(dc**2 + dmg**2, axis=1)
    rows = np.arange(len(mag))
    dc, dmg = dc[rows, k], dmg[rows, k]
    d2 = dc**2 + dmg**2
    d  = np.sqrt(d2)
    nc = np.divide(dc, d, out=np.ones_like(d), where=d > 0)
    nm = np.divide(dmg, d, out=np.zeros_like(d), where=d > 0)
    var_perp = nc**2*(e1**2 + e2**2) + nm**2*e2**2 - 2*nc*nm*e2**2
    return np.exp(-d2/(2*(var_perp + floor**2)))


def membership_CMD(alldata, this_obj, cmd_min=None):

    if this_obj['Name2'] in CMD_SKIP:
        print('{} CMD filter skipped (CMD_SKIP)'.format(this_obj['Name2']))
        return np.ones(len(alldata))

    grid, iso = _cmd_band(this_obj)
    sig = _cmd_core_feh_spread(alldata, this_obj)
    feh = this_obj['feh_guess']
    if np.isfinite(sig):
        lo, hi = feh - CMD_NSIG*sig, feh + CMD_NSIG*sig
        mh_list = grid[(grid >= lo - 0.05) & (grid <= hi + 0.05)]
    else:
        mh_list = []
    if len(mh_list) == 0:
        mh_list = grid[[np.argmin(np.abs(grid - feh))]]
    floor = CMD_FLOOR
    if len(mh_list) == 1:
        floor = CMD_FLOOR_NOSPR
        if (not np.isfinite(sig)) & (this_obj['MV'] < -9.0) & (this_obj['Type'] != 'GC'):
            floor = max(0.35 if this_obj['MV'] < -10.0 else 0.3, CMD_FLOOR_NOSPR)

    g, r, i    = (np.asarray(alldata[b+'mag_o'], float) for b in 'gri')
    ge, re, ie = (np.asarray(alldata[b+'mag_err'], float) for b in 'gri')
    has = lambda m, e: (m > 0) & (e > 0) & (e < 1)
    hg, hr, hi = has(g, ge), has(r, re), has(i, ie)

    n = len(g)
    p_gr, p_gi = np.full(n, np.nan), np.full(n, np.nan)
    m = hg & hr
    if np.any(m):
        r_iso, gr_iso = _cmd_gr_tracks(this_obj['Dist_kpc'], mh_list)
        p_gr[m] = _cmd_prob(r[m], (g - r)[m], ge[m], re[m], r_iso, gr_iso, floor)
    m = hg & hi
    if np.any(m):
        i_iso, gi_iso = _cmd_gi_tracks(iso, grid, this_obj['Dist_kpc'], mh_list)
        p_gi[m] = _cmd_prob(i[m], (g - i)[m], ge[m], ie[m], i_iso, gi_iso, floor)

    # NO g, BUT r AND i (2026-10-24, M. Geha): i vs r-i test on the same band
    # tracks. r-i barely separates RGB metallicities, so this is weaker than
    # the g-based tests, but it rejects stars far off the giant branch (e.g.
    # red M dwarfs). Stars with a single band stay untested (m_nophot).
    p_ri = np.full(n, np.nan)
    m_ri = ~hg & hr & hi
    if this_obj['Name2'] in CMD_RI_SKIP:
        m_ri[:] = False
    ri_max = np.nan
    if np.any(m_ri):
        i_iso, ri_iso = _cmd_ri_tracks(iso, grid, this_obj['Dist_kpc'], mh_list)
        p_ri[m_ri] = _cmd_prob(i[m_ri], (r - i)[m_ri], re[m_ri], ie[m_ri], i_iso, ri_iso, floor)
        ri_max = CMD_RI_MAX
        too_red = ((r - i) - 2*np.sqrt(re**2 + ie**2)) > ri_max
        p_ri[m_ri & too_red] = 0.

    Pmem_cmd = np.fmax(np.fmax(p_gr, p_gi), p_ri)

    for fname, labels in cmd_extra_tracks(this_obj['Name2']):
        rb, grb, ib, gib = _cmd_blue_tracks(this_obj['Dist_kpc'], fname, labels)
        pb_gr, pb_gi = np.full(n, np.nan), np.full(n, np.nan)
        m = hg & hr
        if np.any(m):
            pb_gr[m] = _cmd_prob(r[m], (g - r)[m], ge[m], re[m], rb, grb, floor)
        m = hg & hi
        if np.any(m):
            pb_gi[m] = _cmd_prob(i[m], (g - i)[m], ge[m], ie[m], ib, gib, floor)
        pb_ri = np.full(n, np.nan)
        if np.any(m_ri):
            ib2, rib = _cmd_blue_ri(this_obj['Dist_kpc'], fname, labels)
            pb_ri[m_ri] = _cmd_prob(i[m_ri], (r - i)[m_ri], re[m_ri], ie[m_ri], ib2, rib, floor)
            pb_ri[m_ri & too_red] = 0.
        Pmem_cmd = np.fmax(Pmem_cmd, np.fmax(np.fmax(pb_gr, pb_gi), pb_ri))

    Pmem_cmd[~np.isfinite(Pmem_cmd)] = 1.

    print('{} CMD band [M/H] {:+.2f}..{:+.2f} (sigma_int={}), floor {:.2f}{}{}'.format(
          this_obj['Name2'], np.min(mh_list), np.max(mh_list),
          'nan' if not np.isfinite(sig) else '{:.2f}'.format(sig), floor,
          ''.join(' + ' + f for f, _ in cmd_extra_tracks(this_obj['Name2'])),
          '' if not np.any(m_ri) else ', r-i test {} stars ({} too red)'.format(int(np.sum(m_ri)), int(np.sum(m_ri & too_red)))))
    return Pmem_cmd


######################################################
# REMOVE STARS WITH STRONG NaI lines (2026-09-28, M. Geha)
# P_NaI is a linear ramp in EW(Na I): 1 below NAI_LO, 0 above NAI_HI, averaged over the star's
# Gaussian EW error (closed form, G(z) = z*Phi(z) + phi(z)). Applied only to stars brighter than
# the isochrone dwarf limit (brightest 12 Gyr M_V with log g >= 4 at feh_guess; stars without
# M_V are tested) and with 0 < err <= NAI_ERR_MAX. Replaces the step rule (membership_NaI_v1).
NAI_LO, NAI_HI = 1.0, 1.5
NAI_ERR_MAX    = 1.0
NAI_LOGG_DWARF = 4.0


def mv_dwarf_limit(this_obj):
    """Brightest M_V on the 12 Gyr MS/SGB/RGB (labels 1-3) with log g >= NAI_LOGG_DWARF at
    feh_guess; V from DECam g, r via the Abbott+2021 relation used for MV_o."""
    iso  = ascii.read(DEIMOS_RAW+'/Photometry/isochrones/iso_decam_t12.dat', header_start=13)
    grid = np.unique(iso['MH'])
    s    = (iso['MH'] == grid[np.argmin(np.abs(grid - this_obj['feh_guess']))]) & np.isin(iso['label'], [1, 2, 3])
    g, r = np.asarray(iso['gmag'][s]), np.asarray(iso['rmag'][s])
    gr   = g - r
    V    = np.where(gr <= 0.2, g - 0.465*gr - 0.02, np.where(gr <= 0.7, g - 0.496*gr - 0.015, g - 0.445*gr - 0.062))
    return float(np.min(V[np.asarray(iso['logg'][s]) >= NAI_LOGG_DWARF]))


def membership_NaI(alldata, this_obj):

    ew   = np.asarray(alldata['ew_naI'], float)
    err  = np.asarray(alldata['ew_naI_err'], float)
    mv   = np.asarray(alldata['MV_o'], float)
    Pmem_NaI = np.ones(len(ew))

    mv_lim = mv_dwarf_limit(this_obj)
    test   = (err > 0) & (err <= NAI_ERR_MAX) & np.isfinite(ew) & ~((mv > -900) & (mv > mv_lim))
    if np.any(test):
        s = err[test]
        G = lambda z: z * norm.cdf(z) + norm.pdf(z)
        Pmem_NaI[test] = np.clip(s / (NAI_HI - NAI_LO) *
                                 (G((NAI_HI - ew[test]) / s) - G((NAI_LO - ew[test]) / s)), 0., 1.)
    return Pmem_NaI


######################################################
# PRE-2026-09-28 NaI RULE (step function), kept for reference
# Criteria based on Schiavon+1997
def membership_NaI_v1(alldata, this_obj):

    naI_lim  =  1.0
    nstar    = np.size(alldata)
    Pmem_NaI = np.ones(nstar)

    # OFFICIAL CRITIERIA
    m_rmv    = ((alldata['ew_naI'] - alldata['ew_naI_err']) > naI_lim) & (alldata['MV_o'] < 4.5)
    Pmem_NaI[m_rmv] = 0


    # REDUCE PROBABILITY FOR STARS WITH LARGE ERRORS
    m_rmv    = (alldata['ew_naI'] > 0.75) & (alldata['ew_naI_err'] > 0) & (alldata['MV_o'] < 2.5)
    Pmem_NaI[m_rmv] = 0.7 * Pmem_NaI[m_rmv]
    m_rmv    = (alldata['ew_naI'] > 1.25) & (alldata['ew_naI_err'] > 0) & (alldata['MV_o'] < 4.5)
    Pmem_NaI[m_rmv] = 0.7 * Pmem_NaI[m_rmv]

    return Pmem_NaI



######################################################
# REMOVE FOREGROUND STARS WITH LARGE GAIA PARALLAX 
def membership_parallax(alldata, this_obj):

    nstar         = np.size(alldata)
    Pmem_parallax = np.ones(nstar)

    obj_parallax  = 1./this_obj['Dist_kpc']

    # ONLY TEST STARS WITH AVAILABLE PARALLAX
    m_parallax   =(alldata['gaia_parallax_err'] > 0)


    # REMOVE STARS WITH LARGE MEASURED PARALLAX
    parallax_criteria = alldata['gaia_parallax'] - 3. * alldata['gaia_parallax_err']
    mrm               = parallax_criteria > 2. * obj_parallax        
    Pmem_parallax     = ~(mrm & m_parallax)

    return Pmem_parallax



######################################################
def membership_v_crude(alldata,this_obj):

    # NOT USED TO DETERMINE ANY PROPERTIES     
    min_v = this_obj['v_guess'] - 25
    max_v = this_obj['v_guess'] + 25

    Pmem_crude_v = (alldata['v'] > min_v) & (alldata['v'] < max_v)

    return Pmem_crude_v


######################################
def feh_mean_guess(feh,feh_err,good_feh):

    ngood = np.sum(good_feh)
    feh_mean, feh_sig = mg_wmean(feh,feh_err)


    # REMOVE HIGH OUTLIER, RE-GUESS
    if  ngood > 5:
        a = feh.argsort()
        feh_mean, feh_sig = mg_wmean(feh[a[:-1]],feh_err[a[:-1]])
        if ngood > 15:
            a = feh.argsort()
            feh_mean, feh_sig = mg_wmean(feh[a[1:-3]],feh_err[a[1:-3]])

            if ngood > 25:
                a = feh.argsort()
                feh_mean, feh_sig= mg_wmean(feh[a[3:-5]],feh_err[a[3:-5]])

        # MIN FLOOR
        if (feh_sig < 0.15): 
            feh_sig = 0.15

    return feh_mean, feh_sig

######################################
def membership_feh(alldata, this_obj, flag_HB,Pmem_tmp):


    Pmem_feh = np.ones(np.size(Pmem_tmp))

    Pv_crude = membership_v_crude(alldata, this_obj)
    good_feh = (Pmem_tmp > 0.5) & (alldata['ew_feh_err'] > 0) &  (alldata['ew_feh_err'] < 10) & \
                                 (alldata['MV_o'] < 3.) & (flag_HB != 1) & (Pv_crude == 1)


    if np.sum(good_feh) > 2:
        feh     = alldata['ew_feh'][good_feh]
        feh_err = alldata['ew_feh_err'][good_feh]


        # DETERMINE [FE/H] GUESSES
        feh_tmp, feh_sig_tmp = feh_mean_guess(feh,feh_err,good_feh)


        diff2 = (alldata['ew_feh'] - feh_tmp)**2
        texp  = np.array(diff2 / (2*(np.array(alldata['ew_feh_err'])**2 + (3.*feh_sig_tmp)**2)))
        Pmem_feh[good_feh] = np.exp(-1.*texp[good_feh])

        # APPLY LARGER SIGMA IN LOW-Z DIRECTION FOR DWARFs ONLY
        if (this_obj['Type'] != 'GC'):
            mpoor = (good_feh) & ((alldata['ew_feh'] - feh_tmp) < 0)
            texp  = np.array(diff2 / (2*(np.array(alldata['ew_feh_err'])**2 + (4.*feh_sig_tmp)**2)))
            Pmem_feh[mpoor] = np.exp(-1.*texp[mpoor])


    return Pmem_feh



######################################################
#def membership_MgI(alldata):
#    y = 0.26*alldata['ew_cat']  - 0.5206
#    mgI_lim1 = (alldata['ew_mgI'] - alldata['ew_mgI_err'] > 0.5)  & (alldata['ew_cat'] < 4)
#    mgI_lim2 = (alldata['ew_mgI'] > y)  & (alldata['ew_cat'] >= 4)
#    Pmem_MgI = ~(mgI_lim1 | mgI_lim2)
#    return Pmem_MgI




######################################################
# REMOVE FOREGROUND STARS WITH LARGE PROPER MOTIONS
# USE GUESS PM
def membership_PM(alldata, this_obj, Pmem_tmp):

    Pmem_pm = np.ones(np.size(Pmem_tmp))

    # IF THERE ARE ENOUGH MEASURED PMs
    m_pm    = (alldata['gaia_pmra_err'] > 0) & (alldata['gaia_pmdec_err'] > 0)
    mem_tmp = Pmem_tmp > 0.5
    if (np.sum(m_pm&mem_tmp) > 0):

        Pcrude_v        = membership_v_crude(alldata,this_obj)


        # FOR ALL STARS WITH PMs, CALC AN AVERGAGE WITH REJECTION
        pra_tmp  = sigma_clip(alldata['gaia_pmra'][mem_tmp&m_pm&Pcrude_v], sigma=2, maxiters=3)
        pdec_tmp = sigma_clip(alldata['gaia_pmdec'][mem_tmp&m_pm&Pcrude_v], sigma=2, maxiters=3,cenfunc='mean')
        
        pra_mean, pra_std  = np.mean(pra_tmp),np.std(pra_tmp)
        pdec_mean,pdec_std = np.mean(pdec_tmp),np.std(pdec_tmp)

        cos_dec  = np.cos((np.pi/180.)*this_obj['Dec'])
        diff2    = ((pra_mean - alldata['gaia_pmra'])*cos_dec)**2 + (pdec_mean - alldata['gaia_pmdec'])**2
        pm_sig   =  np.sqrt((pra_std*cos_dec)**2 + pdec_std**2)


        # REJECT STARS WITH ERROR CIRCLES FAR FROM PM CENTER
        pmerr = np.sqrt((alldata['gaia_pmra_err']*cos_dec)**2 + alldata['gaia_pmdec_err']**2)*u.arcsec


        pm_min = PM_TIGHT.get(this_obj['Name2'], 1.0)
        texp     = np.array(diff2 / (2*(np.array(pmerr)**2 + pm_min**2)))
        Pmem_pm[m_pm] = np.exp(-1.*texp[m_pm])
 
        # Relax tolerence inside effective radius (not for PM_TIGHT objects)
        m= (alldata['rproj_arcm'] < this_obj['r_eff_arcm']) & (m_pm) & (this_obj['Name2'] not in PM_TIGHT)
        texp[m]       = np.array(diff2[m] / (2*(np.array(pmerr[m])**2 + 1.5*pm_min**2)))
        Pmem_pm[m] = np.exp(-1.*texp[m])


        # Relax tolerence for large or crowded systems 
        m= (alldata['rproj_arcm'] < 2*this_obj['r_eff_arcm']) & (m_pm) & (this_obj['MV']<-9) & (this_obj['Name2'] not in PM_TIGHT)
        texp[m]       = np.array(diff2[m] / (2*(np.array(pmerr[m])**2 + 2.0*pm_min**2)))
        Pmem_pm[m] = np.exp(-1.*texp[m])
        m= (alldata['rproj_arcm'] < 3*this_obj['r_eff_arcm']) & (m_pm) & (this_obj['MV']<-7)& (this_obj['Type'] == 'GC')
        texp[m]       = np.array(diff2[m] / (2*(np.array(pmerr[m])**2 + 2.0*pm_min**2)))
        Pmem_pm[m] = np.exp(-1.*texp[m])


        m = np.isfinite(Pmem_pm)
        Pmem_pm[~m] = 1


    return Pmem_pm



######################################################
def membership_vdisp(alldata,this_obj,Pmem_tmp):
    
    
    min_v = this_obj['v_guess'] - 3*this_obj['s_guess']
    max_v = this_obj['v_guess'] + 3*this_obj['s_guess']
    crude_v = (alldata['v'] > min_v) & (alldata['v'] < max_v) & (Pmem_tmp > 0.5) &(alldata['flag_var'] != 1)


    # FIRST ITERATION
    v_true   = this_obj['v_guess']
    sig_true = this_obj['s_guess']
    if np.sum(crude_v) > 4:
        v    = alldata['v'][crude_v]
        verr = alldata['v_err'][crude_v]
        v_true,sig_true = mg_wmean(v,verr)
    texp     = np.array(alldata['v'] - v_true)**2 / (2*(alldata['v_err']**2 + (3.*sig_true)**2))
    Pmem_v   = np.exp(-1.*texp)
 


    # SECOND ITERATION,  IF SUFFICIENT NUMBER OF MEMBERS
    Pmem_2 = Pmem_tmp * Pmem_v
    mnew   = (Pmem_2 > 0.5) & (alldata['flag_var'] != 1)

    if np.sum(mnew) > 4:
        v    = alldata['v'][mnew]
        verr = alldata['v_err'][mnew]
        v_true,sig_true = mg_wmean(v,verr)
        texp     = np.array(alldata['v'] - v_true)**2 / (2*(alldata['v_err']**2 + (3.*sig_true)**2))

        # Relax tolerence inside effective radius
        m=alldata['rproj_arcm'] < this_obj['r_eff_arcm']
        texp[m]    = np.array(alldata['v'][m] - v_true)**2 / (2*(alldata['v_err'][m]**2 + (3.5*sig_true)**2))
        Pmem_v = np.exp(-1.*texp)



    m=Pmem_v < 1e-6
    Pmem_v[m] = 0

    return Pmem_v




######################################################
def flag_HB_stars(alldata,this_obj):

    dist= this_obj['Dist_kpc']
    r_hb,gr_hb = plot_isochrone_HB(dist)

    i=2
    if this_obj['feh_guess'] >= -1.45:
        i=1

    # FLAG OBJECT AS HORIZONAL BRANCH STARS VIA DIST TO ISOCHRONES
    dmin, rmin,emin = [],[],[]
    for star in alldata:
        err = np.sqrt(star['gmag_err']**2 + star['rmag_err']**2)
        d2 = (r_hb[i:] - star['rmag_o']-0.05)**2 + (gr_hb[i:] - (star['gmag_o'] - star['rmag_o']))**2
        tmp = np.min(d2)
        dmin.append(np.sqrt(tmp))

        d3 = (r_hb[10:] - star['rmag_o'])**2 + (gr_hb[10:] - (star['gmag_o'] - star['rmag_o']))**2
        tmp3 = np.min(d3)
        rmin.append(np.sqrt(tmp3))

        emin.append(err)

    flag_HB1 = np.array(dmin) < np.sqrt(0.3**2 + np.array(emin)**2)
    flag_HB2 = np.array(rmin) < np.sqrt(0.5**2 + np.array(emin)**2)

    flag_HB = flag_HB1 | flag_HB2



    return 1*flag_HB


######################################################
def flag_variable_stars(alldata):

    # GAIA VARIABILITY: DR3 'VAR'; DR4 'VAR_<class>' = VARIABLE WITH A REAL VARIABLE-STAR
    # CLASS (set in match_gaia, 2026-12-07). DR4 'VARIABLE_NOCLASS' AND 'POSSIBLE' NOT USED.
    gflag = np.char.strip(np.asarray(alldata['gaia_phot_variable_flag']).astype(str))
    gvar = (gflag == 'VAR') | np.char.startswith(gflag, 'VAR_')
    flag_var = (alldata['flag_var'] ==1) | (alldata['flag_short_var'] ==1) | gvar

    return flag_var


######################################################
def flag_velocity_outliers(alldata,Pmem, low=3,high=3):

    x = alldata['v'][Pmem]
    c_std  = x.std()
    c_mean = x.mean()
    size = x.size
    critlower = c_mean - c_std * low
    critupper = c_mean + c_std * high

    Pmem_v = (alldata['v'] >= critlower) & (alldata['v'] <= critupper)
    
        
    return Pmem_v


######################################################
# Its hard to avoid special cases when assigning 
# membership.   Trying to avoid this as much as possible
def special_flowers(this_obj,alldata,Pmem,m_nophot):
    
    # STAR REMOVED BY Torrealba+2016 due to logg
    # https://arxiv.org/pdf/1605.05338
    if this_obj['Name2'] == 'Aqr2':
        m = (Pmem > 0.5) & (alldata['v'] > -50)
        Pmem[m] = 0.3
    
    # STAR REMOVED BY Cerny+25, binary
    if this_obj['Name2'] == 'UNI1':
        m=alldata['objname'] == 'best_708672' # This star is a binary
        Pmem[m]=0.3

  
    # STAR REMOVED BY Longeard+21
    if this_obj['Name2'] == 'Sgr2':
        m = (Pmem > 0.5) & (alldata['v'] > -168)
        Pmem[m] = 0.3


    ## NGC6715 (M54) has heavy Sgr contamination
    # Remove more metal-rich Sgr stars 
    if this_obj['Name2'] == 'N6715':
        m1 = (alldata['ew_feh'] > -0.8)  & (Pmem > 0.5)
        m2 = (alldata['rproj_arcm'] > 3.5) & (Pmem > 0.5)
        Pmem[m1|m2] = 0.3

    # REMOVE M54 STARS FROM SGR
    if this_obj['Name2'] == 'Sgr':
        c_M54 = SkyCoord(ra=283.7638 * u.deg, dec=  -30.4798 * u.deg, frame='icrs')
        c_sgr = SkyCoord(ra=alldata['RA']* u.deg, dec= alldata['DEC']* u.deg, frame='icrs')
        sep   = c_M54.separation(c_sgr)
        m = (alldata['ew_feh'] < -0.8) & (sep.to_value(u.arcmin) < 4) & (Pmem > 0.5)
        Pmem[m] = 0.3 

    
    # Hard to find good photometry
    if (this_obj['Name2'] == 'Pal2') | (this_obj['Name2'] == 'Pal7')| (this_obj['Name2'] == 'Ter5'):
        m_nophot = np.zeros(np.size(m_nophot), dtype=bool)
    
    # Poor photmetry, increase CaT criteria to compensate
    if (this_obj['Name2'] == 'Ter5'):
        nm = (alldata['ew_cat'] < 6)& (Pmem > 0.5)
        Pmem[nm] = 0.3 
    if (this_obj['Name2'] == 'Pal2'):
        nm = (alldata['ew_cat'] < 3)& (Pmem > 0.5)
        Pmem[nm] = 0.3 
    
    if (this_obj['Name2'] == 'CVn2'):
        nm = (Pmem > 0.5)& (Pmem < 0.65)
        Pmem[nm] = Pmem[nm]*0.8

    return Pmem,m_nophot


######################################################
def has_colour(alldata):
    """True where a star has a usable colour: g plus r or i, or r plus i."""
    g, r, i = (np.asarray(alldata[b+'mag_o'], float) > 0 for b in 'gri')
    return (g & (r | i)) | (r & i)


def flag_good_data(alldata):

    m_err = (alldata['v_err'] > 15) | (alldata['v_err'] <= 0)

    # REMOVE SERENDIPS THAT DON"T PASS STRICTER QUALITY CUTS
    m_ser1 = (alldata['objname'] == 'SERENDIP') & (alldata['v_chi2'] > 50) & (alldata['SN'] < 50) 
    m_ser2 = (alldata['objname'] == 'SERENDIP') & ~has_colour(alldata)

    flag_poor = m_err | m_ser1 | m_ser2
    alldata['Pmem'][flag_poor] = 0
    
    flag_good = ~flag_poor


    return flag_good

######################################################
######################################################
def find_members(alldata,this_obj):
    


    # FLAG HB AND VARIBALE STARS
    flag_HB       = flag_HB_stars(alldata,this_obj)
    flag_var      = flag_variable_stars(alldata)


    flag_good       = flag_good_data(alldata)
    Pmem_cmd        = membership_CMD(alldata, this_obj)
    Pmem_EW         = membership_NaI(alldata, this_obj)
    Pmem_parallax   = membership_parallax(alldata, this_obj)


    all_flags1      = flag_good * Pmem_cmd  * Pmem_EW * Pmem_parallax
    Pmem_pm         = membership_PM(alldata, this_obj, all_flags1)

    if this_obj['Name2'] == 'UNI1':
        Pmem_pm = np.ones(np.size(Pmem_pm))

    all_flags2      = all_flags1 * Pmem_pm


    Pmem_feh        = membership_feh(alldata, this_obj,flag_HB,all_flags2)
    Pmem_v          = membership_vdisp(alldata,this_obj,all_flags2*Pmem_feh*~flag_var)


    Pmem            =  all_flags2 * Pmem_v * Pmem_feh


    # SET POOR OBJECTS TO -1 
    mlow = Pmem < 0.0001
    Pmem[mlow] = 0
    mbad = flag_good == 0
    Pmem[mbad] = -1.


    # BINARY MEMBERSHIP THRESHOLD
    # REMOVE STARS WITH NO PHOTOEMTRY: NEED A COLOUR -- g PLUS r OR i
    # (2026-10-23; was g AND r, which dropped PAndAS g,i stars), OR r AND i
    # with no g (2026-10-24, tested on i vs r-i). Single-band stars excluded.
    m_nophot       = ~has_colour(alldata)



    Pmem,m_nophot = special_flowers(this_obj,alldata,Pmem,m_nophot)
    
    Pmem_novar     =  Pmem * ~flag_var 

    P_thresh = 0.5
    m  = (Pmem_novar >= P_thresh) & ~m_nophot
    Pmem_novar[m]  = 1
    Pmem_novar[~m] = 0


    return Pmem, Pmem_novar, Pmem_cmd, Pmem_EW,Pmem_parallax,Pmem_pm,Pmem_feh,Pmem_v



    
