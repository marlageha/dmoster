'''
Photometric color limits on template Teff for low-S/N stars (velocity review B17).

Every star is fitted with the finest template grid (grid1). Stars with
S/N <= TEMPLATE_COLOR_SN_MAX (those that used the coarse grid3 before) are
restricted to grid1 Teff values near the Teff predicted from their dereddened
color: all grid Teffs within +/-1 sigma of the color-Teff curve, plus the
TEMPLATE_COLOR_MIN_TEFF grid Teffs nearest the prediction.

Colors come from the latest combined catalog (full_dmost_alldata_<date>_<sys>.fits)
whose stars lie near the mask, matched by RA/Dec. g-r is used if valid, else g-i,
else no color restriction. If both are valid but their predicted Teffs differ by
more than COLOR_AGREE_TEFF, the photometry is inconsistent and no restriction
is applied (color type 'xx').
'''
import os
import re
import glob
import numpy as np
from astropy.io import fits
from astropy.coordinates import SkyCoord
import astropy.units as u


TEMPLATE_COLOR_SN_MAX  = 10.    # color restriction applies at S/N <= this
TEMPLATE_COLOR_MIN_TEFF = 3     # always allow at least this many grid Teffs
COLOR_ERR_MAX          = 0.1    # mag; color error (quadrature) must be below this
MATCH_RADIUS           = 1.25   # arcsec, as in dmost_photometry_gaia.match_photometry
MATCH_RADIUS_SERENDIP  = 2.0    # arcsec, serendipitous sources
CATALOG_SEARCH_DEG     = 0.5    # use catalogs with any star this close to the mask center

# Template Teff vs dereddened color, from template fits at S/N >= 25 in all
# systems (velocity_review_figs/b17_curves.py; 3-sigma-clipped quartics).
# Colors outside 'range' are held at the range end.
COLOR_TEFF = {
    'gr': dict(coef=[958.6059144264096, -4201.798374435994, 5204.346193514325,
                     -3769.394716608205, 6696.4004300252],
               sigma=311.4950056458012, range=(-0.35, 1.7)),
    'gi': dict(coef=[161.38452038327353, -900.9550308540478, 1553.3020733859803,
                     -2050.3960764695894, 6536.963323409213],
               sigma=295.8457412004716, range=(-0.6, 2.6)),
}

# g-r AND g-i MUST AGREE (velocity review B17b, user 2026-12-09): PREDICTED
# Teffs WITHIN 2 x THE COMBINED CURVE SCATTER (sqrt(311^2 + 296^2) = 430 K).
# LIN3_4 60942 (g-r -0.48 -> 8850 K, g-i 0.31 -> 6030 K; bad r) AND 61424
# (g-r 0.97 -> 4950 K, g-i 2.33 -> 3550 K; M dwarf) WERE FORCED ONTO HOT
# TEMPLATES BY g-r; PRODUCTION FIT BOTH AT 3500 K.
COLOR_AGREE_TEFF = 2.*np.hypot(COLOR_TEFF['gr']['sigma'], COLOR_TEFF['gi']['sigma'])


def phot_catalog_dir():
    '''Directory of combined catalogs: $DMOST_PHOT_DIR, else $DEIMOS_REDUX/dmost_alldata/.'''
    d = os.getenv('DMOST_PHOT_DIR')
    if d is None:
        d = os.path.join(os.getenv('DEIMOS_REDUX', ''), 'dmost_alldata')
    return d


def latest_catalogs(cat_dir):
    '''Latest full_dmost_alldata_<date>_<sys>.fits per system (dated names only).'''
    latest = {}
    for f in glob.glob(os.path.join(cat_dir, 'full_dmost_alldata_*.fits')):
        m = re.match(r'.*full_dmost_alldata_(\d{8}[a-z]?)_(.+)\.fits$', f)
        if m is None:
            continue
        date, system = m.groups()
        if (system not in latest) or (date > latest[system][0]):
            latest[system] = (date, f)
    return [f for d, f in latest.values()]


def _valid(mag, err):
    mag = np.asarray(mag, float)
    err = np.asarray(err, float)
    return np.isfinite(mag) & (mag > 0) & (mag < 30) & np.isfinite(err) & (err >= 0)


def _curve_teff(color, ctype):
    '''Color-Teff curve (vectorized), color held at the fitted range ends.'''
    p = COLOR_TEFF[ctype]
    return np.polyval(p['coef'], np.clip(np.asarray(color, float), *p['range']))


def read_catalog_colors(file):
    '''RA, Dec, color, color type ('gr', 'gi' or '') and color error for one catalog.'''
    with fits.open(file, memmap=True) as h:
        d = h[1].data
        ra, dec = np.asarray(d['RA'], float), np.asarray(d['DEC'], float)
        g, r, i = [np.asarray(d[c], float) for c in ('gmag_o', 'rmag_o', 'imag_o')]
        ge, re_, ie = [np.asarray(d[c], float) for c in ('gmag_err', 'rmag_err', 'imag_err')]
    gr_err = np.hypot(ge, re_)
    gi_err = np.hypot(ge, ie)
    ok_gr = _valid(g, ge) & _valid(r, re_) & (gr_err < COLOR_ERR_MAX)
    ok_gi = _valid(g, ge) & _valid(i, ie) & (gi_err < COLOR_ERR_MAX)
    color = np.where(ok_gr, g - r, np.where(ok_gi, g - i, np.nan))
    ctype = np.where(ok_gr, 'gr', np.where(ok_gi, 'gi', ''))
    cerr  = np.where(ok_gr, gr_err, np.where(ok_gi, gi_err, np.nan))
    # BOTH COLORS VALID BUT INCONSISTENT: NO COLOR RESTRICTION (B17b)
    both = ok_gr & ok_gi
    if np.any(both):
        t_gr = _curve_teff(g[both] - r[both], 'gr')
        t_gi = _curve_teff(g[both] - i[both], 'gi')
        bad  = np.zeros(len(g), bool)
        bad[np.where(both)[0]] = np.abs(t_gr - t_gi) > COLOR_AGREE_TEFF
        color = np.where(bad, np.nan, color)
        ctype = np.where(bad, 'xx', ctype)
        cerr  = np.where(bad, np.nan, cerr)
    return ra, dec, color, ctype, cerr


def match_slit_colors(slits, cat_dir=None):
    '''
    Color and color type for each slit, matched by RA/Dec to the combined
    catalogs near the mask. Unmatched slits get nan and ''.
    '''
    n = len(slits)
    color = np.full(n, np.nan)
    ctype = np.full(n, '', dtype='U2')
    if cat_dir is None:
        cat_dir = phot_catalog_dir()
    ra = np.asarray(slits['RA'], float)
    dec = np.asarray(slits['DEC'], float)
    has_pos = np.isfinite(ra) & np.isfinite(dec) & (ra != 0)
    if (not os.path.isdir(cat_dir)) or (not np.any(has_pos)):
        return color, ctype

    center = SkyCoord(np.median(ra[has_pos]) * u.deg, np.median(dec[has_pos]) * u.deg)
    serendip = np.asarray(slits['serendip'] > 0) if 'serendip' in slits.colnames else np.zeros(n, bool)
    radius = np.where(serendip, MATCH_RADIUS_SERENDIP, MATCH_RADIUS)
    best_sep = np.full(n, np.inf)
    sc = SkyCoord(ra[has_pos] * u.deg, dec[has_pos] * u.deg)
    idx_pos = np.where(has_pos)[0]

    for file in latest_catalogs(cat_dir):
        try:
            cra, cdec, ccol, ctyp, _ = read_catalog_colors(file)
        except Exception:
            continue
        ok = np.isfinite(cra) & np.isfinite(cdec)
        if not np.any(ok):
            continue
        ccat = SkyCoord(cra[ok] * u.deg, cdec[ok] * u.deg)
        if np.min(center.separation(ccat).deg) > CATALOG_SEARCH_DEG:
            continue
        j, sep, _ = sc.match_to_catalog_sky(ccat)
        sep = sep.arcsec
        for k, (jj, ss) in enumerate(zip(j, sep)):
            i = idx_pos[k]
            if (ss < radius[i]) and (ss < best_sep[i]):
                best_sep[i] = ss
                color[i] = ccol[ok][jj]
                ctype[i] = ctyp[ok][jj]
    return color, ctype


def predicted_teff(color, ctype):
    '''Teff from the color-Teff curve, color held at the fitted range ends; nan if no color.'''
    if (ctype not in COLOR_TEFF) or (not np.isfinite(color)):
        return np.nan, np.nan
    p = COLOR_TEFF[ctype]
    return float(_curve_teff(color, ctype)), float(p['sigma'])


def allowed_teffs(tpred, sigma, grid_teffs, nmin=TEMPLATE_COLOR_MIN_TEFF):
    '''Grid Teffs within +/-sigma of tpred, plus the nmin grid Teffs nearest tpred.'''
    grid = np.unique(np.asarray(grid_teffs, float))
    near = grid[np.argsort(np.abs(grid - tpred), kind='stable')[:nmin]]
    within = grid[np.abs(grid - tpred) <= sigma]
    return np.union1d(near, within)


def template_teff_from_filename(path):
    '''Teff from a dmost template name, e.g. grid1/dmost_lte_4000_5.0_0.0_.fits -> 4000.'''
    m = re.search(r'dmost_lte_(\d+)_', os.path.basename(path))
    return float(m.group(1)) if m else np.nan
