#!/usr/bin/env python3
"""makeTable.py - SLFM flamelet table (PDF-Library) for flameletSpumaFoam, with Cantera.

1. Steady counterflow diffusion flamelets, strain continuation up to extinction
   and down to the lowest requested chi. Bilger Z, chi = 2*D*|dZ/dx|^2,
   D = lambda/(rho*cp); chi_st (chi at Z_st) labels each flamelet.
2. Presumed beta-PDF in Z, weights from the regularised incomplete beta
   function on cell edges. Favre means of T, Y, mu, D = lambda/(rho*cp) and of
   the local chi; harmonic mean for rho.
   The mean local chi must not decrease along the family at any node.
3. Binary PDF-Library, format 0.4, adiabatic (40-byte tags, float64 LE, blocks
   [nS][nZ]), then an independent validation of the written files (validation.json).

Usage: edit SETTINGS below (defaults: tutorial/DLR_A), then run on a compute node
  python3 makeTable.py
A cache (<out>.work) keeps every converged 1D solve. If max_seconds is reached
the script stops with exit code 75: run it again to resume.
Needs Python 3, Cantera 3.2, NumPy, SciPy.
"""
import hashlib
import json
import os
import struct
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import cantera as ct
from scipy.special import betainc

# --------------------------------------------------------------------------- #
#  SETTINGS (values of tutorial/DLR_A)
# --------------------------------------------------------------------------- #
SETTINGS = dict(
    out="PDF-Library",                               # table directory (never overwritten)
    mech="gri30.yaml",                               # Cantera mechanism
    fuel="CH4:0.221, H2:0.332, N2:0.447",            # fuel stream, mole fractions
    Tfuel=292.0,                                     # K
    oxidizer="O2:0.20832, N2:0.78368, H2O:0.008",    # oxidizer stream, mole fractions
    Tox=292.0,                                       # K
    pressure=99000.0,                                # Pa, = pRef of the case
    chi=[0.2, 0.35, 0.5, 0.75, 1, 1.5, 2, 3, 4, 5, 6, 8, 10, 12, 15, 18, 20, 25, 30,
         35, 40, 50, 60, 70, 80, 100, 120, 140, 160, 180],   # chi_st [1/s]
    # Z and S = Zvar/(Z(1-Z)) axes: a number of nodes (automatic grid: Z refined
    # around Z_st, S geometric from 0 to 0.98 plus S = 1) or an explicit increasing list
    # (Z from 0 to 1, S from 0 to at most 1; S = 1 = fully segregated, two Diracs)
    Z=259,
    S=31,
    # start of the counterflow: change only if the first flamelet does not converge
    mdot=0.3,                     # fuel mass flux [kg/m2/s]
    oxidizer_mdot_ratio=1.3109,   # oxidizer/fuel mass-flux ratio
    width=0.03,                   # domain width [m]
    max_seconds=float("inf"),     # stop with exit 75 after this time; run again to resume
)

# Fixed choices: unity Lewis number (consistent with chi = 2 D |grad Z|^2), inlet
# contamination checks.
INTERNAL = dict(transport="unity-Lewis-number", boundary_tolerance=1e-5, domain_growth=1.5,
                max_domain_expansions=4)
OS_TAG = 40
FIELDS = ('temperature', 'density', 'mu', 'diffusivity', 'mean_chi')


class GenerationPaused(RuntimeError):
    """Time limit reached; rerun the same command to resume."""


class DomainTruncationError(ValueError):
    """A burning solution still fails the inlet composition check after the retries."""


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_suffix('.tmp.json')
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True)+'\n')
    os.replace(tmp, path)


# --------------------------------------------------------------------------- #
#  Grids
# --------------------------------------------------------------------------- #
def z_grid_zst(zst, n, peak=4.0, peak_width=0.05, lean=2.0, lean_width=0.02,
               rich=1.0, rich_width=0.02):
    """Nodes equidistribute 1 + peak*exp(-((Z-Zst)/peak_width)^2) + lean*exp(-Z/lean_width)
    + rich*exp(-(1-Z)/rich_width); the node nearest to Z_st is moved onto Z_st."""
    if not (0.0 < zst < 1.0) or n < 5:
        raise ValueError('z_grid_zst needs 0 < Z_st < 1 and at least 5 nodes')
    zf = np.linspace(0.0, 1.0, 200001)
    dens = (1.0 + peak*np.exp(-((zf - zst)/peak_width)**2)
            + lean*np.exp(-zf/lean_width) + rich*np.exp(-(1.0 - zf)/rich_width))
    cdf = np.concatenate(([0.0], np.cumsum(0.5*(dens[1:] + dens[:-1])*np.diff(zf))))
    z = np.interp(np.linspace(0.0, 1.0, n), cdf/cdf[-1], zf)
    z[0], z[-1] = 0.0, 1.0
    j = 1 + int(np.argmin(np.abs(z[1:-1] - zst)))
    z[j] = zst
    if not np.all(np.diff(z) > 0):
        raise ValueError('z_grid_zst produced a non-increasing grid')
    return z


def s_grid(n, smax=0.98, r=1.17):
    """Normalised variance S_i = smax*(r^i-1)/(r^(n-1)-1)."""
    i = np.arange(n)
    return smax * (r**i - 1.0) / (r**(n - 1) - 1.0)


# --------------------------------------------------------------------------- #
#  1. Flamelets
# --------------------------------------------------------------------------- #
def pure_stream_props(gas, T, comp, pressure):
    gas.TPX = T, pressure, comp
    return dict(T=gas.T, rho=gas.density, cp=gas.cp_mass,
                lam=gas.thermal_conductivity, mu=gas.viscosity,
                h=gas.enthalpy_mass, mw=gas.mean_molecular_weight,
                Y=gas.Y.copy())


def stoich_mixture_fraction(gas, fuel, oxidizer):
    gas.set_equivalence_ratio(1.0, fuel, oxidizer, basis="mole")
    return gas.mixture_fraction(fuel, oxidizer, basis="mole", element="Bilger")


def extract_flamelet(f, Zst):
    """h, Y and local chi = 2*lambda/(rho*cp)*|dZ/dx|^2 sorted by Z, and chi_st."""
    Z = f.mixture_fraction("Bilger")
    x = f.grid
    alpha = f.thermal_conductivity / (f.density * f.cp_mass)
    dZdx = np.gradient(Z, x)
    chi = 2.0 * alpha * dZdx**2
    idx = np.argsort(Z)
    Zs = Z[idx]
    prof = dict(h=f.enthalpy_mass[idx], Y=f.Y[:, idx], chi=chi[idx])
    chi_st = float(np.interp(Zst, Zs, prof["chi"]))
    return Zs, prof, chi_st


def props_from_hpy(gas, h, Y, pressure):
    """One thermodynamic state per node from interpolated h and Y (keeps the EOS)."""
    h = np.asarray(h, dtype=float)
    Y = np.asarray(Y, dtype=float).copy()
    if Y.shape != (gas.n_species, h.size) or not np.isfinite(Y).all():
        raise ValueError('Invalid species array for HPY reconstruction')
    if not np.isfinite(h).all() or not np.isfinite(pressure) or pressure <= 0:
        raise ValueError('Non-finite enthalpy or invalid pressure')
    if Y.min() < -1e-10 or np.max(np.abs(Y.sum(axis=0)-1.0)) > 1e-8:
        raise ValueError('Species are negative or not normalized')
    Y = np.maximum(Y, 0.0)
    Y /= Y.sum(axis=0)
    states = ct.SolutionArray(gas, shape=h.size)
    states.HPY = h, pressure, Y.T
    return dict(T=states.T.copy(), rho=states.density.copy(),
                cp=states.cp_mass.copy(), lam=states.thermal_conductivity.copy(),
                mu=states.viscosity.copy(), h=states.enthalpy_mass.copy(),
                mw=states.mean_molecular_weight.copy(), Y=states.Y.T.copy())


def validate_unfiltered(gas, props, pressure, label='flamelet'):
    """EOS, enthalpy and sum(Y) of single states (never of PDF means)."""
    states = ct.SolutionArray(gas, shape=len(props['T']))
    states.TPY = props['T'], pressure, props['Y'].T
    errors = dict(
        density_relative=float(np.max(np.abs(props['rho']/states.density-1))),
        enthalpy_J_kg=float(np.max(np.abs(props['h']-states.enthalpy_mass))),
        sum_Y=float(np.max(np.abs(props['Y'].sum(axis=0)-1))),
    )
    if (not all(np.isfinite(list(errors.values())))
            or errors['density_relative'] > 1e-9
            or errors['enthalpy_J_kg'] > .01 or errors['sum_Y'] > 1e-10):
        raise ValueError(f'{label}: thermodynamic inconsistency: {errors}')
    return errors


def regrid(Zs, prof, Zg, fuel_ps, ox_ps, nsp, gas, pressure):
    """Profiles on the fixed Z grid; Z = 0 and Z = 1 are the exact pure streams (chi = 0)."""
    h = np.interp(Zg, Zs, prof['h'])
    Y = np.empty((nsp, len(Zg)))
    for j in range(nsp):
        Y[j] = np.interp(Zg, Zs, prof["Y"][j])
    out = props_from_hpy(gas, h, Y, pressure)
    for k, ps in ((0, ox_ps), (-1, fuel_ps)):
        for q in ("T", "rho", "cp", "lam", "mu", "h", "mw"):
            out[q][k] = ps[q]
        out["Y"][:, k] = ps["Y"]
    out["chi"] = np.interp(Zg, Zs, prof["chi"])
    out["chi"][[0, -1]] = 0.0    # pure streams: no mixing, chi = 0 (not numerical residue)
    return out


# ---- Inlet check and domain enlargement ----------------------------------- #
def inlet_error(flame, fuel_y, oxidizer_y):
    delta = np.stack((np.abs(flame.Y[:, 0] - fuel_y),
                      np.abs(flame.Y[:, -1] - oxidizer_y)))
    if not np.isfinite(delta).all():
        raise ValueError('Non-finite inlet composition')
    side, species = np.unravel_index(np.argmax(delta), delta.shape)
    return dict(max_mass_fraction_difference=float(delta[side, species]),
                side=('fuel', 'oxidizer')[side], species_index=int(species))


def enlarge_domain(flame, factor):
    """Add cold inlet regions, keep the reacting-zone nodes, scale inlet fluxes by factor."""
    if not np.isfinite(factor) or factor <= 1:
        raise ValueError('Domain growth must be finite and greater than one')
    old = flame.to_array()
    grid = old.grid - old.grid[0]
    width = grid[-1]
    velocity = old.velocity
    crossings = np.flatnonzero((velocity[:-1] > 0) & (velocity[1:] <= 0))
    if not len(crossings):
        raise ValueError('Cannot enlarge a counterflow without a stagnation plane')
    j = int(crossings[0])
    stagnation = grid[j] + (grid[j+1]-grid[j])*velocity[j]/(velocity[j]-velocity[j+1])
    left = (factor-1)*stagnation
    shifted = grid + left
    end = width * factor
    new_grid = np.concatenate((np.linspace(0., left, 9)[:-1], shifted,
                               np.linspace(shifted[-1], end, 9)[1:]))
    full_grid = np.r_[0., shifted, end]
    new = ct.SolutionArray(flame.gas, shape=len(new_grid),
                           extra={name: np.zeros(len(new_grid)) for name in old.extra})
    new.grid = new_grid
    new.velocity = np.interp(new_grid, full_grid,
                             np.r_[velocity[0]*factor, velocity, velocity[-1]*factor])
    for name in old.extra:
        if name in ('grid', 'velocity'):
            continue
        values = getattr(old, name)
        setattr(new, name, np.interp(new_grid, shifted, values))
    temperature = np.interp(new_grid, shifted, old.T,
                            left=flame.fuel_inlet.T, right=flame.oxidizer_inlet.T)
    composition = np.column_stack([
        np.interp(new_grid, shifted, old.Y[:, k],
                  left=flame.fuel_inlet.Y[k], right=flame.oxidizer_inlet.Y[k])
        for k in range(flame.gas.n_species)])
    new.TPY = temperature, flame.P, composition
    flame.fuel_inlet.mdot *= factor
    flame.oxidizer_inlet.mdot *= factor
    flame.from_array(new)


def recover_boundary(flame, solve_once, fuel_y, oxidizer_y, tolerance,
                     growth, max_expansions, record=None):
    """Solve; while the inlets are contaminated, enlarge the domain and solve again."""
    if (not np.isfinite(tolerance) or tolerance <= 0
            or not np.isfinite(growth) or growth <= 1
            or max_expansions < 0 or int(max_expansions) != max_expansions):
        raise ValueError('Invalid domain recovery settings')
    for attempt in range(max_expansions + 1):
        solve_once()
        check = inlet_error(flame, fuel_y, oxidizer_y)
        check.update(width=float(flame.grid[-1] - flame.grid[0]),
                     mdot=float(flame.fuel_inlet.mdot),
                     expansion=attempt,
                     boundary_pass=check['max_mass_fraction_difference'] <= tolerance)
        if record is not None:
            record(check)
        if check['boundary_pass']:
            return check
        if attempt == max_expansions:
            raise DomainTruncationError(
                f"Inlet contamination {check['max_mass_fraction_difference']:.6g} "
                f"exceeds {tolerance:g} at {check['side']} after {attempt} domain "
                f"expansions (width={check['width']:.6g} m); no table written")
        enlarge_domain(flame, growth)


# ---- Cache of converged 1D solves ------------------------------------------ #
class ContinuationCache:
    def __init__(self, path, configuration):
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        manifest = self.path/'configuration.json'
        if manifest.exists():
            if json.loads(manifest.read_text()) != configuration:
                raise ValueError('Continuation configuration changed; use a new output path')
        else:
            atomic_json(manifest, configuration)

    def files(self, request):
        key = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()[:24]
        return self.path/(key+'.yaml'), self.path/(key+'.json')

    def load(self, flame, request, seed_sha256=None):
        state, marker = self.files(request)
        if not marker.exists():
            return None
        info = json.loads(marker.read_text())
        if info['request'] != request:
            raise ValueError('Continuation cache key mismatch')
        if info['status'] == 'failed':
            # A failure counts only for the same starting state.
            failures = info.get('failures_by_seed', {})
            if info.get('seed_sha256') is not None:
                failures = {info['seed_sha256']: info['message'], **failures}
            if seed_sha256 is None or seed_sha256 not in failures:
                return None
            info = dict(info, message=failures[seed_sha256], seed_sha256=seed_sha256)
        if info['status'] == 'converged':
            if hashlib.sha256(state.read_bytes()).hexdigest() != info['sha256']:
                raise ValueError(f'Corrupt continuation checkpoint: {state}')
            flame.restore(str(state), name='sol')
        return info

    def save(self, flame, request, failure=None, seed_sha256=None):
        state, marker = self.files(request)
        info = {'request': request, 'status': 'failed' if failure else 'converged'}
        if failure:
            info['message'] = str(failure)
            info['seed_sha256'] = seed_sha256
            failures = {}
            if marker.exists():
                previous = json.loads(marker.read_text())
                if previous.get('status') == 'failed':
                    failures.update(previous.get('failures_by_seed', {}))
                    if previous.get('seed_sha256') is not None:
                        failures[previous['seed_sha256']] = previous['message']
            if seed_sha256 is not None:
                failures[seed_sha256] = str(failure)
            info['failures_by_seed'] = failures
        else:
            tmp = state.with_suffix('.tmp.yaml')
            flame.save(str(tmp), name='sol', overwrite=True)
            os.replace(tmp, state)
            info['sha256'] = hashlib.sha256(state.read_bytes()).hexdigest()
        atomic_json(marker, info)
        return info


def sweep_flamelets(cfg, Zg, chi_targets):
    """Strain continuation up to extinction and down to the lowest chi target.
    Returns the burning flamelets [(chi_st, props on Zg)] sorted by chi_st."""
    gas = ct.Solution(cfg["mech"], transport_model=cfg["transport"])
    nsp = gas.n_species
    fuel_ps = pure_stream_props(gas, cfg["Tfuel"], cfg["fuel"], cfg["pressure"])
    ox_ps = pure_stream_props(gas, cfg["Tox"], cfg["oxidizer"], cfg["pressure"])
    Zst = stoich_mixture_fraction(gas, cfg["fuel"], cfg["oxidizer"])
    print(f"[flamelet] Z_st (Bilger) = {Zst:.4f}   transport = {cfg['transport']}")

    gas.TPX = cfg["Tox"], cfg["pressure"], cfg["oxidizer"]
    f = ct.CounterflowDiffusionFlame(gas, width=cfg['width'])
    f.transport_model = cfg["transport"]
    f.P = cfg["pressure"]
    f.fuel_inlet.X = cfg["fuel"];      f.fuel_inlet.T = cfg["Tfuel"]
    f.oxidizer_inlet.X = cfg["oxidizer"]; f.oxidizer_inlet.T = cfg["Tox"]
    mdot = cfg['initial_mdot']
    f.fuel_inlet.mdot = mdot
    f.oxidizer_inlet.mdot = cfg['oxidizer_mdot_ratio'] * mdot
    f.set_refine_criteria(ratio=3.0, slope=0.10, curve=0.20, prune=0.03)

    scratch = os.path.abspath(cfg['out'])+'.work'
    configuration = {k: cfg[k] for k in ('fuel', 'oxidizer', 'Tfuel', 'Tox', 'pressure', 'transport')}
    mechanism_path = next((p for p in [cfg['mech']]+[os.path.join(d, cfg['mech'])
                           for d in ct.get_data_directories()] if os.path.isfile(p)), None)
    if mechanism_path is None:
        raise ValueError('Cannot identify mechanism file for reproducible continuation')
    configuration.update(chi=list(map(float, chi_targets)), Z=Zg.tolist(),
                         initial_mdot=float(cfg['initial_mdot']),
                         oxidizer_mdot_ratio=float(cfg['oxidizer_mdot_ratio']),
                         width=cfg['width'], boundary_tolerance=cfg['boundary_tolerance'],
                         cantera_version=ct.__version__,
                         mechanism_sha256=hashlib.sha256(open(mechanism_path, 'rb').read()).hexdigest(),
                         generator_sha256=hashlib.sha256(open(__file__, 'rb').read()).hexdigest(),
                         domain_growth=cfg['domain_growth'],
                         max_domain_expansions=cfg['max_domain_expansions'])
    cache = ContinuationCache(scratch, configuration)
    started = time.monotonic()
    deadline = started+cfg['max_seconds']
    next_progress = started+60.
    active_request = None

    def interrupt(_):
        nonlocal next_progress
        now = time.monotonic()
        if now >= next_progress:
            print(f'[progress] elapsed={now-started:.0f}s solving={active_request}', flush=True)
            next_progress = now+60.
        if now >= deadline:
            raise GenerationPaused('Batch deadline reached')
        return 0.
    f.set_interrupt(interrupt)
    state = os.path.join(scratch, ".flame_state.yaml")        # last converged
    state0 = os.path.join(scratch, ".flame_state0.yaml")      # first solution
    Tfloor = max(cfg["Tfuel"], cfg["Tox"]) + 150.0            # below: extinguished
    flames = []

    # auto=True restarts from a cold guess (4x slower); it is used only for the
    # first solve and as a fallback when the direct continuation step fails.
    domain_checks = []
    current_seed = 'initial-guess'
    accepted_seed = current_seed

    def solve_here(tag_, auto=False):
        nonlocal current_seed, accepted_seed
        t0 = time.time()
        restored = []

        def solve_once():
            nonlocal current_seed, active_request
            interrupt(0)
            request = dict(stage=tag_.strip(),
                           mdot=float(f'{f.fuel_inlet.mdot:.14g}'),
                           width=float(f'{f.grid[-1]-f.grid[0]:.14g}'))
            hit = cache.load(f, request, seed_sha256=current_seed)
            restored.append(hit is not None)
            if hit is not None and hit['status'] == 'failed':
                raise ct.CanteraError(hit['message'])
            if hit is None:
                active_request = request
                print(f'[solve] {request} seed={current_seed[:16]}', flush=True)
                try:
                    try:
                        f.solve(loglevel=0, auto=auto if len(restored) == 1 else False)
                    except ct.CanteraError:
                        if auto and len(restored) == 1:
                            raise
                        f.solve(loglevel=0, auto=True)
                    if f.T.max() < Tfloor:
                        raise ct.CanteraError('Extinguished steady solution')
                except ct.CanteraError as exc:
                    cache.save(f, request, failure=exc, seed_sha256=current_seed)
                    raise
                hit = cache.save(f, request)
            current_seed = hit['sha256']

        def record(check):
            check = dict(check, stage=tag_.strip(),
                         species=gas.species_names[check['species_index']])
            domain_checks.append(check)
            atomic_json(os.path.join(scratch, 'domain_checks.json'),
                        dict(checks=domain_checks))
            if not check['boundary_pass']:
                print(f"[domain] rejected {tag_.strip()}: "
                      f"{check['side']} {check['species']} error="
                      f"{check['max_mass_fraction_difference']:.6g}, "
                      f"width={check['width']:.6g} m; "
                      f"expansion {check['expansion']}/"
                      f"{cfg['max_domain_expansions']}", flush=True)
        check = recover_boundary(f, solve_once, fuel_ps['Y'], ox_ps['Y'],
                                 cfg['boundary_tolerance'],
                                 cfg['domain_growth'],
                                 cfg['max_domain_expansions'], record)
        impurity = check['max_mass_fraction_difference']
        m = float(f.fuel_inlet.mdot)
        Zs, prof, chi_st = extract_flamelet(f, Zst)
        props = regrid(Zs, prof, Zg, fuel_ps, ox_ps, nsp, gas, cfg['pressure'])
        validate_unfiltered(gas, props, cfg['pressure'], f'chi={chi_st:g}')
        flames.append((chi_st, props))
        f.save(state, name="sol", overwrite=True)
        accepted_seed = current_seed
        print(f"[flamelet] {tag_}: mdot={m:.4g}  chi_st={chi_st:.4g} 1/s  "
              f"Tmax={f.T.max():.0f} K impurity={impurity:.3g} "
              f"({'cached, ' if all(restored) else ''}{time.time()-t0:.0f} s, {len(f.grid)} pt)",
              flush=True)
        return chi_st

    chi0 = solve_here("start", auto=True)
    f.save(state0, name="sol", overwrite=True)
    mdot = float(f.fuel_inlet.mdot)
    mdot0 = mdot
    seed0 = accepted_seed

    # 1) upwards to extinction: on failure go back and halve the step (log scale)
    chi_max_target = 1.05 * float(np.max(chi_targets))
    factor = 1.5
    chi_new = chi0
    while factor > 1.02 and chi_new < chi_max_target:
        trial = mdot * factor
        f.fuel_inlet.mdot = trial
        f.oxidizer_inlet.mdot = cfg['oxidizer_mdot_ratio'] * trial
        try:
            chi_new = solve_here("up   ")
            mdot = float(f.fuel_inlet.mdot)
            if chi_new > chi_max_target:
                break
        except ct.CanteraError:
            f.restore(state, name="sol")
            current_seed = accepted_seed
            factor = factor ** 0.5
            print(f"[flamelet] step reduced: factor={factor:.3f}", flush=True)

    # 2) downwards to the lowest target: the domain widens with the lower flux
    f.restore(state0, name="sol")
    current_seed = seed0
    mdot = mdot0
    chi_lo = chi0
    target_lo = 0.8*float(min(chi_targets))
    while chi_lo > target_lo and mdot > 1e-5:
        mdot /= 1.6
        f.flame.grid = f.grid * 1.6
        f.fuel_inlet.mdot = mdot
        f.oxidizer_inlet.mdot = cfg['oxidizer_mdot_ratio'] * mdot
        try:
            chi_lo = solve_here("down ")
            mdot = float(f.fuel_inlet.mdot)
        except ct.CanteraError:
            print(f"[flamelet] lower limit reached at chi_st={chi_lo:.3g}", flush=True)
            break

    flames.sort(key=lambda t: t[0])
    keep = [flames[0]]
    for c, p in flames[1:]:
        if c > keep[-1][0] * 1.01:
            keep.append((c, p))
    print(f"[flamelet] {len(keep)} burning flamelets, chi_st = "
          f"{keep[0][0]:.3g} .. {keep[-1][0]:.3g} 1/s")

    return keep, gas.species_names


def _mix_props(a, b, w, gas, pressure):
    """Intermediate flamelet: h, Y linear in w (log-linear in chi_st), then HPY;
    local chi profile a**(1-w)*b**w."""
    out = props_from_hpy(gas, (1-w)*a['h']+w*b['h'],
                         (1-w)*a['Y']+w*b['Y'], pressure)
    out['chi'] = a['chi']**(1.0 - w) * b['chi']**w
    return out


def interp_to_chi_axis(flames, chi_axis, gas, pressure):
    """Flamelets on the requested chi_st nodes; no extrapolation outside the solved range."""
    chis = np.array([c for c, _ in flames])
    out = []
    for chi in chi_axis:
        if chi < chis[0] or chi > chis[-1]:
            raise ValueError(f'Requested chi={chi:g} outside solved burning '
                             f'range [{chis[0]:g}, {chis[-1]:g}]; no extrapolation')
        elif chi == chis[0]:
            out.append(flames[0][1])
        elif chi == chis[-1]:
            out.append(flames[-1][1])
        else:
            i = int(np.searchsorted(chis, chi)) - 1
            w = (np.log(chi) - np.log(chis[i])) / (np.log(chis[i+1]) - np.log(chis[i]))
            out.append(_mix_props(flames[i][1], flames[i+1][1], w, gas, pressure))
    return out


# --------------------------------------------------------------------------- #
#  2. Beta-PDF
# --------------------------------------------------------------------------- #
def beta_weight_matrix(Zg, Sg, zeps=1e-6):
    """W[iS][iZt][iZ] = I(a,b; e_{i+1}) - I(a,b; e_i) on cell edges (exact for a,b < 1).
    S = 0 and pure streams: Dirac. S = 1: two Diracs at Z = 0 and Z = 1."""
    nZ, nS = len(Zg), len(Sg)
    edges = np.empty(nZ + 1)
    edges[0], edges[-1] = 0.0, 1.0
    edges[1:-1] = 0.5 * (Zg[:-1] + Zg[1:])
    W = np.zeros((nS, nZ, nZ))
    W[0] = np.eye(nZ)
    for iS in range(1, nS):
        S = Sg[iS]
        if S == 1.0:
            # fully segregated limit: two Diracs, weight 1-Zt at Z = 0 and Zt at Z = 1
            W[iS, :, 0] = 1.0 - Zg
            W[iS, :, -1] = Zg
            continue
        gam = (1.0 - S) / S
        for j, Zt in enumerate(Zg):
            if Zt < zeps or Zt > 1.0 - zeps:
                W[iS, j, j] = 1.0
                continue
            a = max(Zt * gam, 1e-8)
            b = max((1.0 - Zt) * gam, 1e-8)
            w = np.diff(betainc(a, b, edges))
            s = w.sum()
            W[iS, j] = w / s if s > 0 else 0.0
            if s <= 0:
                W[iS, j, j] = 1.0
    return W


def convolve_slice(props, W):
    """Fields [nS][nZ]: Favre means, harmonic mean for rho, D = Favre mean of lambda/(rho*cp)."""
    nS, nZ, _ = W.shape
    Wf = W.reshape(nS * nZ, nZ)
    out = {}
    for k in ("T", "mu"):
        out[k] = (Wf @ props[k]).reshape(nS, nZ)
    out["rho"] = 1.0 / (Wf @ (1.0 / props["rho"])).reshape(nS, nZ)
    out["D"] = (Wf @ (props["lam"] / (props["rho"] * props["cp"]))).reshape(nS, nZ)
    out["chi"] = (Wf @ props["chi"]).reshape(nS, nZ)
    nsp = props["Y"].shape[0]
    Yc = (Wf @ props["Y"].T).reshape(nS, nZ, nsp)
    out["Y"] = np.moveaxis(Yc, 2, 0)
    return out


def check_mean_chi_monotone(slices, Zg, Sg, chi_st):
    """Mean local chi must not decrease along the family at any (S, Z) node; stop otherwise.
    Returns the number of adjacent equal pairs."""
    C = np.array([sl["chi"] for sl in slices])
    if not np.isfinite(C).all() or C.min() < 0:
        raise ValueError("Mean local chi must be finite and non-negative")
    d = np.diff(C, axis=0)
    bad = np.argwhere(d < 0)
    if len(bad):
        rows = []
        for k, iS, iZ in bad[np.argsort(d[d < 0])][:20]:
            rows.append(dict(S=float(Sg[iS]), Z=float(Zg[iZ]), iS=int(iS), iZ=int(iZ),
                             chi_st_pair=[float(chi_st[k]), float(chi_st[k + 1])],
                             mean_chi_pair=[float(C[k, iS, iZ]), float(C[k + 1, iS, iZ])],
                             decrease=float(-d[k, iS, iZ]),
                             relative_decrease=float(-d[k, iS, iZ] / max(C[k, iS, iZ], 1e-300))))
        raise ValueError(f"Mean local chi decreases along the flamelet family at {len(bad)} "
                         f"(pair, S, Z) entries; worst 20: {json.dumps(rows)}")
    return int((d == 0).sum())


# --------------------------------------------------------------------------- #
#  3. PDF-Library: write and validate
# --------------------------------------------------------------------------- #
def _tag(fh, s):
    b = s.encode("ascii")
    assert len(b) < OS_TAG, s
    fh.write(b + b"\x00" * (OS_TAG - len(b)))


def _block(fh, A):
    fh.write(np.ascontiguousarray(A, dtype="<f8").tobytes())


def write_library(out, Zg, Sg, chi_axis, slices, species):
    """<out>/LookUpTable.out (chi_st labels) and <out>/SR_k.bin, one file per flamelet."""
    nZ, nS, nsp = len(Zg), len(Sg), len(species)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "LookUpTable.out"), "w") as fh:
        fh.write(f"Adiabatic\nnc {nsp}\nchi {len(chi_axis)}\n")
        for c in chi_axis:
            fh.write(f"{c:e}\n")
    for k, sl in enumerate(slices):
        with open(os.path.join(out, f"SR_{k+1}.bin"), "wb") as fh:
            _tag(fh, "version"); _tag(fh, "0.4")
            _tag(fh, "nc");  fh.write(struct.pack("<i", nsp))
            _tag(fh, "mf");  fh.write(struct.pack("<i", nZ))
            fh.write(np.asarray(Zg, "<f8").tobytes())
            _tag(fh, "mfv"); fh.write(struct.pack("<i", nS))
            fh.write(np.asarray(Sg, "<f8").tobytes())
            _tag(fh, "temperature");  _block(fh, sl["T"])      # K
            _tag(fh, "density");      _block(fh, sl["rho"])    # kg/m3
            _tag(fh, "mu");           _block(fh, sl["mu"])     # Pa s
            _tag(fh, "diffusivity");  _block(fh, sl["D"])      # m2/s
            _tag(fh, "mean_chi");     _block(fh, sl["chi"])    # 1/s
            for j, name in enumerate(species):
                _tag(fh, name)
                _block(fh, sl["Y"][j])
    print(f"[write] library written in {out}  "
          f"(nZ={nZ}, nS={nS}, nChi={len(chi_axis)}, nc={nsp})")


def read_slice(path):
    b = Path(path).read_bytes(); off = 0

    def tag():
        nonlocal off
        v = b[off:off+40].split(b'\0', 1)[0].decode(); off += 40; return v

    def integer():
        nonlocal off
        v = struct.unpack_from('<i', b, off)[0]; off += 4; return v

    def doubles(n):
        nonlocal off
        v = np.frombuffer(b, '<f8', n, off); off += 8*n; return v
    if tag() != 'version' or tag() != '0.4': raise ValueError('Not a format 0.4 library file')
    if tag() != 'nc': raise ValueError('Missing species count')
    nsp = integer()
    if tag() != 'mf': raise ValueError('Missing Z axis')
    nz = integer(); z = doubles(nz)
    if tag() != 'mfv': raise ValueError('Missing S axis')
    ns = integer(); s = doubles(ns)
    fields = {}
    for name in FIELDS:
        if tag() != name: raise ValueError(f'Unexpected field instead of {name}')
        fields[name] = doubles(nz*ns).reshape(ns, nz)
    names = []; ys = []
    for _ in range(nsp):
        names.append(tag()); ys.append(doubles(nz*ns).reshape(ns, nz))
    if off != len(b): raise ValueError('Unexpected binary size')
    return z, s, fields, names, np.array(ys)


def validate(library, mech, pressure, h0):
    """Re-read the written binaries: EOS at S = 0, enthalpy at S = 0 against the in-memory
    flamelet enthalpy h0[k] (not stored), species and positivity everywhere."""
    gas = ct.Solution(mech); root = Path(library)
    toks = (root/'LookUpTable.out').read_text().split(); j = toks.index('chi'); n = int(toks[j+1])
    chis = np.array(toks[j+2:j+2+n], dtype=float)
    result = {'library': str(library), 'mechanism': str(mech), 'pressure_Pa': pressure,
              'cantera_version': ct.__version__, 'rows': [], 'pass': True}
    for i, chi in enumerate(chis):
        z, s, f, names, Y = read_slice(root/f'SR_{i+1}.bin')
        if names != gas.species_names or s[0] != 0: raise ValueError('Species ordering or S=0 mismatch')
        states = ct.SolutionArray(gas, shape=len(z)); states.TPY = f['temperature'][0], pressure, Y[:, 0, :].T
        er = float(np.max(np.abs(f['density'][0]/states.density-1)))
        eh = float(np.max(np.abs(h0[i]-states.enthalpy_mass)))
        ey = float(np.max(np.abs(Y.sum(axis=0)-1)))
        finite = bool(all(np.isfinite(v).all() for v in f.values()) and np.isfinite(Y).all())
        positive = bool(all((f[k] > 0).all() for k in ('temperature', 'density', 'mu', 'diffusivity')))
        ok = finite and positive and er < 1e-9 and eh < .01 and ey < 1e-10 and Y.min() > -1e-12
        result['rows'].append(dict(chi=float(chi), max_density_relative_error=er,
                                   max_enthalpy_error_J_kg=eh, max_sum_Y_error=ey, pass_check=bool(ok)))
        result['pass'] = result['pass'] and bool(ok)
    return result


# --------------------------------------------------------------------------- #
def fail(message):
    sys.exit(f'makeTable: {message}')


def make_axes(Z, S, zst):
    """Z and S axes from a number of nodes (automatic) or from explicit lists."""
    if isinstance(Z, (int, np.integer)):
        Zg = z_grid_zst(zst, n=int(Z))
    else:
        Zg = np.array(Z, dtype=float)
        if Zg.ndim != 1 or len(Zg) < 3 or Zg[0] != 0.0 or Zg[-1] != 1.0 or not np.all(np.diff(Zg) > 0):
            fail('Z list must be strictly increasing from 0 to 1 (at least 3 nodes)')
    if isinstance(S, (int, np.integer)):
        # geometric nodes from 0 to 0.98, plus the fully segregated limit S = 1
        Sg = np.append(s_grid(n=int(S) - 1), 1.0)
    else:
        Sg = np.array(S, dtype=float)
        if Sg.ndim != 1 or len(Sg) < 2 or Sg[0] != 0.0 or Sg[-1] > 1.0 or not np.all(np.diff(Sg) > 0):
            fail('S list must be strictly increasing from 0 to at most 1 (at least 2 nodes)')
    if len(Zg) < 5 or len(Sg) < 2:
        fail('Z needs at least 5 nodes and S at least 2')
    return Zg, Sg


def generate(args):
    if (args.width <= 0 or args.mdot <= 0 or args.oxidizer_mdot_ratio <= 0 or args.max_seconds <= 0):
        fail('width, mdot, oxidizer_mdot_ratio and max_seconds must be positive')
    chi_axis = sorted(args.chi)
    if not np.isfinite(chi_axis).all() or min(chi_axis) <= 0 or len(set(chi_axis)) != len(chi_axis):
        fail('chi must contain distinct positive values')
    cfg = dict(mech=args.mech, fuel=args.fuel, oxidizer=args.oxidizer,
               Tfuel=args.Tfuel, Tox=args.Tox, pressure=args.pressure,
               transport=args.transport, out=args.out, width=args.width, initial_mdot=args.mdot,
               oxidizer_mdot_ratio=args.oxidizer_mdot_ratio,
               boundary_tolerance=args.boundary_tolerance,
               domain_growth=args.domain_growth, max_domain_expansions=args.max_domain_expansions,
               max_seconds=args.max_seconds)

    zst = float(stoich_mixture_fraction(ct.Solution(args.mech), args.fuel, args.oxidizer))
    Zg, Sg = make_axes(args.Z, args.S, zst)
    j = int(np.argmin(np.abs(Zg - zst)))
    print(f'[axes] Z: {len(Zg)} nodes, Z_st={zst:.5f}, dZ near Z_st={np.diff(Zg)[min(j, len(Zg)-2)]:.3g}; '
          f'S: {len(Sg)} nodes, max {Sg[-1]:.3g}', flush=True)

    t0 = time.time()
    flames, species = sweep_flamelets(cfg, Zg, chi_axis)
    # output axis: requested nodes inside the solved burning range, plus its endpoints
    requested_chi = list(chi_axis)
    lo, hi = flames[0][0], flames[-1][0]
    chi_axis = sorted(set([c for c in chi_axis if lo <= c <= hi] + [lo, hi]))
    print(f'[axis] requested {requested_chi}; resolved output {chi_axis}', flush=True)
    gas = ct.Solution(args.mech, transport_model=args.transport)
    on_axis = interp_to_chi_axis(flames, chi_axis, gas, args.pressure)
    checks = [validate_unfiltered(gas, p, args.pressure, f'chi={c:g}')
              for c, p in zip(chi_axis, on_axis)]

    W = beta_weight_matrix(Zg, Sg)
    slices = [convolve_slice(p, W) for p in on_axis]
    ties = check_mean_chi_monotone(slices, Zg, Sg, chi_axis)
    print(f"[chi] mean local chi non-decreasing along the family; equal adjacent pairs: {ties}",
          flush=True)

    building = args.out+'.building'
    write_library(building, Zg, Sg, chi_axis, slices, species)
    atomic_json(os.path.join(building, 'generation.json'), dict(
        configuration=json.load(open(cfg['out']+'.work/configuration.json')),
        solved_chi_range=[lo, hi], requested_chi=requested_chi,
        output_chi=chi_axis, output_chi_meaning='chi_st label of each flamelet (family parameter)',
        lookup_coordinate='per-node block mean_chi: Favre beta-PDF mean of the local '
                          'chi(Z)=2*D*|dZ/dx|^2 of the flamelet', mean_chi_equal_adjacent_pairs=ties,
        boundary_checks=json.load(open(cfg['out']+'.work/domain_checks.json'))['checks'],
        thermodynamic_checks=checks,
        zero_chi='absent: first node is the lowest converged burning flamelet; '
                 'the direct lookup saturates below it',
        pdf_density='harmonic average under Favre PDF', z_grid=dict(Zst=zst, nZ=len(Zg))))
    os.rename(building, args.out)
    Tall = np.array([s["T"] for s in slices])
    print(f"[check] T in [{Tall.min():.0f}, {Tall.max():.0f}] K, total time {time.time()-t0:.0f} s")
    return [p['h'] for p in on_axis]      # enthalpy at S = 0, for validate()


def main():
    for k, v in SETTINGS.items():
        print(f'[settings] {k} = {v}', flush=True)
    args = SimpleNamespace(**SETTINGS, **INTERNAL)
    output = Path(args.out)
    if output.exists():
        fail('output already exists; choose a new directory (tables are never overwritten)')
    try:
        h0 = generate(args)
    except GenerationPaused as exc:
        print(f"[paused] {exc}; rerun the same command", flush=True)
        return 75
    report = validate(str(output), args.mech, args.pressure, h0)
    atomic_json(output / "validation.json", report)
    if not report["pass"]:
        print(f"[failed] table validation failed: {output / 'validation.json'}", flush=True)
        return 1
    print(f"[complete] validated table: {output}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
