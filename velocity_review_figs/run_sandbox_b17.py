# Sandbox rerun of one mask with the velocity-review code, timing each stage.
# usage: python run_sandbox.py <mask> <ncpu>
import sys, os, time, json
SB = os.environ.get('SANDBOX_ROOT','/Users/marla.geha/data_pypeit_sandbox_velreview/')
os.environ['DEIMOS_REDUX'] = SB
os.environ.setdefault('DEIMOS_RAW', '/Users/marla.geha/Dropbox/DEIMOS/')
sys.path.insert(0, '/Users/marla.geha/claude-projects/dmoster/scripts')
sys.path.insert(0, '/Users/marla.geha/claude-projects/dmoster')
sys.path.insert(0, '/Users/marla.geha/claude-projects')
import matplotlib; matplotlib.use('Agg')
import warnings; warnings.filterwarnings('ignore')

if __name__ == '__main__':
    mk, ncpu = sys.argv[1], int(sys.argv[2])
    assert os.path.realpath(SB + mk + '/dmost').startswith(SB), 'dmost dir must be a sandbox copy'
    import run_dmost as R
    T = {}
    def timed(mod, name, label):
        f = getattr(mod, name)
        def w(*a, **k):
            t = time.time(); out = f(*a, **k); T[label] = T.get(label, 0) + time.time() - t
            json.dump(T, open(SB + mk + '/stage_times.json', 'w'), indent=1)
            return out
        setattr(mod, name, w)
    timed(R.dmost_telluric, 'run_telluric_mask', 'telluric')
    timed(R.dmost_chip_gap, 'run_chip_gap', 'chip_gap')
    timed(R.dmost_chi2_template, 'run_chi2_templates', 'chi2_template')
    timed(R.dmost_emcee, 'run_emcee', 'emcee_exposures')
    timed(R.dmost_coadd_emcee, 'run_coadd_emcee', 'emcee_coadd')
    timed(R.dmost_combine_exp, 'combine_exp', 'combine')
    timed(R.dmost_EW, 'run_coadd_EW', 'EW')
    t0 = time.time()
    R.run_dmost(mk, rerun_chi2=1, rerun_emcee=1, rerun_coadd=1, ncpu=ncpu)
    T['total'] = time.time() - t0; T['ncpu'] = ncpu
    json.dump(T, open(SB + mk + '/stage_times.json', 'w'), indent=1)
    print(mk, 'DONE', T)
