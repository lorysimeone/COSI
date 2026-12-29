import time

t_start = time.perf_counter()
_last_mark = t_start


def log_step(step_name: str) -> None:
    # Misuro il tempo trascorso dall'ultimo blocco completato e aggiorno il marcatore temporale
    global _last_mark
    now = time.perf_counter()
    delta = now - _last_mark
    total = now - t_start
    print(f"[TIMER] {step_name}: {delta:.2f}s (totale: {total:.2f}s)")
    _last_mark = now


import sys
import pickle
import hashlib
import inspect
import logging
import warnings
from pathlib import Path
import sys as _sys

_fit_function_dir = (Path(__file__).resolve().parent.parent / "MAXIJ1820+070/model")
if str(_fit_function_dir) not in _sys.path:
    _sys.path.insert(0, str(_fit_function_dir))

from fit_function_comptt import comptt_power_model

logging.basicConfig(level=logging.INFO)  # attivo i log informativi durante l'esecuzione

from cosipy import BinnedData
from cosipy.response.FullDetectorResponse import FullDetectorResponse
from cosipy.response import BinnedThreeMLModelFolding, BinnedInstrumentResponse, BinnedThreeMLPointSourceResponse, PointSourceResponse
from cosipy.statistics import PoissonLikelihood
from cosipy.background_estimation import FreeNormBinnedBackground
from cosipy.interfaces import ThreeMLPluginInterface
from cosipy.data_io import EmCDSBinnedData
from histpy import Histogram

import astropy.units as u
import yaml
from astropy.time import Time
import numpy as np
from scipy.integrate import IntegrationWarning
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from threeML import PointSource, Model, JointLikelihood, DataList
from astromodels import Parameter

# compTT ha un piccolo rumore numerico che fa scattare avvisi innocui di scipy.quad nel folding
warnings.filterwarnings("ignore", category=IntegrationWarning)

CACHE_ROOT_DIR = (Path(__file__).resolve().parent.parent / "")
CACHE_PSR_DIR = CACHE_ROOT_DIR / "cache_psr"
CACHE_BKG_DIR = CACHE_ROOT_DIR / "cache_bkg"
CACHE_SC_DIR = CACHE_ROOT_DIR / "cache_sc"
CACHE_FIT_DIR = CACHE_ROOT_DIR / "cache_fit"


def _file_stamp(path: Path) -> str:
    # Recupero percorso assoluto e timestamp di modifica per individuare il file in cache
    p = Path(path).resolve()
    return f"{p}:{p.stat().st_mtime_ns}"


def _load_time_window(yaml_path: Path):
    # Leggo tmin e tmax dal file YAML se presenti e li restituisco come Astropy Time (come in download_and_binning)
    with open(yaml_path, "r") as f:
        cfg = yaml.safe_load(f) or {}
    tmin = cfg.get("tmin")
    tmax = cfg.get("tmax")
    if tmin is None or tmax is None:
        return None, None
    return Time(float(tmin), format="unix"), Time(float(tmax), format="unix")


def _time_window_tag(t_start_win, t_stop_win) -> str:
    # Identificativo testuale dell'intervallo temporale, usato nei nomi delle cache
    if t_start_win is None or t_stop_win is None:
        return "full"
    return f"{t_start_win.unix:.1f}_{t_stop_win.unix:.1f}"


def _fit_model_fingerprint(fit_fn) -> str:
    # Estraggo il codice sorgente della funzione di fit e, se disponibile, il timestamp del suo file
    parts = [f"{getattr(fit_fn, '__module__', '')}.{getattr(fit_fn, '__qualname__', str(fit_fn))}"]
    try:
        parts.append(inspect.getsource(fit_fn))
    except Exception:
        pass
    try:
        src_file = inspect.getsourcefile(fit_fn)
        if src_file:
            parts.append(_file_stamp(Path(src_file)))
    except Exception:
        pass
    return "\n".join(parts)


def get_cached_sc_path(sc_orientation_path: Path, yaml_path: Path) -> Path:
    # Costruisco il percorso atteso della SpacecraftHistory (ristretta alla finestra ON) in cache
    time_tag = _time_window_tag(*_load_time_window(yaml_path))
    h = hashlib.sha1()
    h.update(_file_stamp(sc_orientation_path).encode())
    h.update(time_tag.encode())
    return CACHE_SC_DIR / f"sc_history_{time_tag}_{h.hexdigest()[:10]}.pkl"


def get_cached_bkg_path(bkg_data_path: Path, yaml_path: Path, axes=("Em", "Phi", "PsiChi")) -> Path:
    # Costruisco il percorso atteso di total_bkg in cache
    h = hashlib.sha1()
    h.update(_file_stamp(bkg_data_path).encode())
    h.update(_file_stamp(yaml_path).encode())
    h.update(",".join(axes).encode())
    return CACHE_BKG_DIR / f"total_bkg_{h.hexdigest()[:10]}_60gg.h5"


def get_cached_psr_path(l: float, b: float, sc_orientation_path: Path, dr_path: Path, yaml_path: Path, nside: int) -> Path:
    # Costruisco il percorso atteso della PSR in cache
    h = hashlib.sha1()
    for p in (sc_orientation_path, dr_path, yaml_path):
        p = Path(p)
        h.update(str(p.resolve()).encode())
        h.update(str(p.stat().st_mtime_ns).encode())
    time_tag = _time_window_tag(*_load_time_window(yaml_path))
    h.update(f"{l:.6f}_{b:.6f}_{nside}_{time_tag}".encode())
    return CACHE_PSR_DIR / f"psr_l{l:.4f}_b{b:.4f}_{h.hexdigest()[:10]}_60gg.h5"


def get_cached_fit_path(
    fit_fn,
    l: float,
    b: float,
    nside: int,
    sc_orientation_path: Path,
    yaml_path: Path,
    source_data_path: Path,
    bkg_data_path: Path,
    dr_path: Path,
) -> Path:
    # Calcolo un hash univoco includendo funzione di fit, coordinate, binning e timestamp dei file di input
    h = hashlib.sha1()
    h.update(_fit_model_fingerprint(fit_fn).encode())
    h.update(f"l={l:.8f};b={b:.8f};nside={nside}".encode())
    for p in (sc_orientation_path, yaml_path, source_data_path, bkg_data_path, dr_path):
        h.update(_file_stamp(p).encode())
    fn_name = getattr(fit_fn, "__name__", "fit_fn")
    return CACHE_FIT_DIR / f"fit_{fn_name}_{h.hexdigest()[:12]}.pkl"


def attach_cached_psr(psr_template, cache_path: Path, point_source: PointSource):
    # Collego la PSR pre-calcolata alle copie generate durante il folding
    if not cache_path.exists():
        raise FileNotFoundError(f"PSR in cache non trovata ({cache_path}). Esegui prima download_and_binning.py")

    loaded_psr = PointSourceResponse.open(cache_path)
    coord = point_source.position.sky_coord.copy()
    original_copy = psr_template.copy

    def cached_copy():
        new = original_copy()
        new._psr = loaded_psr
        new._last_convolved_source_skycoord = coord.copy()
        return new

    psr_template.copy = cached_copy
    print(f"PSR caricata da {cache_path}")


def prepare_cosi_plugin(
    sc_orientation_path: Path,
    yaml_path: Path,
    source_data_path: Path,
    bkg_data_path: Path,
    dr_path: Path,
):
    # Carico la storia del satellite già preparata in cache
    sc_cache = get_cached_sc_path(sc_orientation_path, yaml_path)
    if not sc_cache.exists():
        raise FileNotFoundError(f"SpacecraftHistory non trovata in cache ({sc_cache}). Esegui prima download_and_binning_data.")
    with open(sc_cache, "rb") as f:
        sc_orientation = pickle.load(f)
    print(f"SpacecraftHistory caricata da {sc_cache}")

    # Carico i dati binnati della sorgente già prodotti dal binning
    source_binned = BinnedData(yaml_path)
    source_binned.load_binned_data_from_hdf5(binned_data=source_data_path)

    # Carico total_bkg già proiettato e messo in cache
    bkg_cache = get_cached_bkg_path(bkg_data_path, yaml_path, axes=("Em", "Phi", "PsiChi"))
    if not bkg_cache.exists():
        raise FileNotFoundError(f"total_bkg non trovato in cache ({bkg_cache}). Esegui prima download_and_binning_data.")
    total_bkg = Histogram.open(bkg_cache)
    print(f"total_bkg caricato da {bkg_cache}")

    single_bkg_fit = True
    bkg_dist = {"total_bkg": total_bkg + sys.float_info.min}

    # Sommo conteggi sorgente e fondo per formare il dataset totale
    data = EmCDSBinnedData(source_binned.binned_data.project("Em", "Phi", "PsiChi") + total_bkg)

    # Inizializzo modello di fondo, risposta strumentale e plugin 3ML
    bkg = FreeNormBinnedBackground(bkg_dist, sc_history=sc_orientation, copy=False)
    dr = FullDetectorResponse.open(str(dr_path))
    instrument_response = BinnedInstrumentResponse(dr, data)
    psr = BinnedThreeMLPointSourceResponse(
        data=data,
        instrument_response=instrument_response,
        sc_history=sc_orientation,
        energy_axis=dr.axes["Ei"],
        polarization_axis=dr.axes["Pol"] if "Pol" in dr.axes.labels else None,
        nside=2 * data.axes["PsiChi"].nside,
    )
    response = BinnedThreeMLModelFolding(data=data, point_source_response=psr)
    like_fun = PoissonLikelihood(data, response, bkg)
    cosi = ThreeMLPluginInterface("cosi", like_fun, response, bkg)

    for bkg_label in bkg_dist.keys():
        cosi.bkg_parameter[bkg_label] = Parameter(
            bkg_label,
            1,
            min_value=0,
            max_value=100 if single_bkg_fit else 20,
            delta=0.05,
            unit=u.Hz,
        )

    return cosi, response, bkg, source_binned, data, psr


data_path_ori_bkg = (Path(__file__).resolve().parent.parent / "ori_bkg_yaml")
data_path_MAXIJ1820_hard = (Path(__file__).resolve().parent.parent / "MAXIJ1820+070")

sc_orientation_path = data_path_ori_bkg / "DC4_final_530km_3_month_with_slew_1sbins_GalacticEarth_SAA.fits"
yaml_path = data_path_ori_bkg / "DC4_60gg.yaml"
source_data_path = data_path_MAXIJ1820_hard / "MAXIJ1820_hard_binned_data_60gg.hdf5"
bkg_data_path = data_path_MAXIJ1820_hard / "bkg_binned_data_60gg.hdf5"
dr_path = data_path_ori_bkg / "ResponseContinuum.o3.e100_10000.b10log.s10396905069491.m2284.filtered.nonsparse.binnedimaging.imagingresponse.h5"

cosi, response, bkg, source_binned, data, psr = prepare_cosi_plugin(
    sc_orientation_path=sc_orientation_path,
    yaml_path=yaml_path,
    source_data_path=source_data_path,
    bkg_data_path=bkg_data_path,
    dr_path=dr_path,
)
log_step("Preparazione plugin, dati e risposta strumentale")

# Definisco il modello di sorgente puntiforme con compTT (XSPEC) + powerlaw
l = 35.8535
b = 10.15915
fit_fn = comptt_power_model

spectral_shape = fit_fn()

point_source = PointSource("source", l=l, b=b, spectral_shape=spectral_shape)
model = Model(point_source)
model.display(complete=True)  # controllo a schermo quali parametri sono liberi e quali fissi

nside = 2 * data.axes["PsiChi"].nside
psr_cache = get_cached_psr_path(
    l=l,
    b=b,
    sc_orientation_path=sc_orientation_path,
    dr_path=dr_path,
    yaml_path=yaml_path,
    nside=nside,
)

response.set_model(model)
attach_cached_psr(psr, psr_cache, point_source)
log_step("Caricamento PSR da cache e collegamento modello")

fit_cache_path = get_cached_fit_path(
    fit_fn=fit_fn,
    l=l,
    b=b,
    nside=nside,
    sc_orientation_path=sc_orientation_path,
    yaml_path=yaml_path,
    source_data_path=source_data_path,
    bkg_data_path=bkg_data_path,
    dr_path=dr_path,
)

# Parametri liberi dello spettro: nome nel modello composto -> (componente, nome nella componente)
FREE_PARS = {
    "kt_1": ("comptt", "kt"),
    "norm_1": ("comptt", "norm"),
    "K_2": ("tail", "K"),
    "index_2": ("tail", "index"),
}
FLUX_BANDS = [(100.0, 300.0), (300.0, 1000.0), (100.0, 10000.0)]  # bande per i flussi integrati (keV)
KEV_TO_ERG = (1.0 * u.keV).to_value(u.erg)
N_SAMPLES = 2000  # numero di estrazioni usate per propagare gli errori


def energy_flux(e_grid, dnde, band):
    # Integro E * dN/dE nella banda richiesta e converto in erg / (cm2 s)
    e_band = np.geomspace(band[0], band[1], 500)
    return float(np.trapezoid(e_band * np.interp(e_band, e_grid, dnde), e_band) * KEV_TO_ERG)


if fit_cache_path.exists():
    # Carico direttamente i risultati del fit e la banda d'errore salvati in cache
    with open(fit_cache_path, "rb") as f:
        fit_payload = pickle.load(f)
    print(f"Risultato del fit caricato da {fit_cache_path} (salto like.fit e propagazione errori)")
    log_step("Caricamento fit ed errori da cache")
else:
    # Eseguo il fit con 4 parametri spettrali liberi (kT_e, norm, K, index) più il fondo
    like = JointLikelihood(model, DataList(cosi), verbose=False)
    like.fit()
    log_step("Fit statistico (like.fit)")

    results = like.results
    results.display()

    spec_opt = results.optimized_model["source"].spectrum.main.shape
    comp_comptt, comp_tail = spec_opt.functions
    components = {"comptt": comp_comptt, "tail": comp_tail}

    energy = np.geomspace(100.0, 10000.0, 400)  # keV

    # Valuto lo spettro ottimizzato e le due singole componenti
    flux_comptt = np.asarray(comp_comptt(energy), dtype=float)
    flux_tail = np.asarray(comp_tail(energy), dtype=float)
    flux_best = flux_comptt + flux_tail

    # Estraggo valori, errori e campioni (correlati fra loro) dei parametri liberi
    best, err, samples = {}, {}, {}
    for name in FREE_PARS:
        par = getattr(spec_opt, name)
        best[name] = float(par.value)
        if not par.free:
            err[name] = 0.0  # parametro fissato in fit_function_comptt.py
            continue
        var = results.get_variates(par.path)
        err[name] = float(var.std)
        if var.std > 10.0 * max(abs(par.value), 1e-12):
            print(f"ATTENZIONE: {name} non è vincolato, lo tengo al best fit nella banda d'errore")
            continue
        samples[name] = np.asarray(var.samples, dtype=float)

    # Propago gli errori ricalcolando lo spettro per ogni estrazione: compTT di XSPEC accetta solo
    # parametri scalari, e così le correlazioni (in particolare kT_e - norm) sono conservate
    n_draws = min([N_SAMPLES] + [s.size for s in samples.values()])
    draws = {"comptt": np.empty((n_draws, energy.size)), "tail": np.empty((n_draws, energy.size))}
    for i in range(n_draws):
        kwargs = {"comptt": {}, "tail": {}}
        for name, (comp, par_name) in FREE_PARS.items():
            kwargs[comp][par_name] = float(samples[name][i]) if name in samples else best[name]
        for comp, function in components.items():
            draws[comp][i] = function.evaluate_at(energy, **kwargs[comp])
    draws["total"] = draws["comptt"] + draws["tail"]

    # Calcolo la banda d'errore al 68% attorno al best fit
    flux_lo, flux_median, flux_hi = np.percentile(draws["total"], [16, 50, 84], axis=0)

    # Calcolo i flussi integrati (erg / cm2 / s) del totale e delle componenti, con intervallo al 68%
    band_fluxes = {}
    for comp, flux in (("total", flux_best), ("comptt", flux_comptt), ("tail", flux_tail)):
        for band in FLUX_BANDS:
            sampled = [energy_flux(energy, d, band) for d in draws[comp]]
            lo, hi = np.percentile(sampled, [16, 84])
            band_fluxes[(comp, band)] = (energy_flux(energy, flux, band), float(lo), float(hi))
    log_step("Propagazione errori e intervalli al 68%")

    expectation = response.expectation()
    expectation_bkg = bkg.expectation(copy=True)

    fit_payload = {
        "energy": energy,
        "flux_best": flux_best,
        "flux_comptt": flux_comptt,
        "flux_tail": flux_tail,
        "flux_median": flux_median,
        "flux_lo": flux_lo,
        "flux_hi": flux_hi,
        "best": best,
        "err": err,
        "fixed": {p.name: float(p.value) for p in spec_opt.parameters.values() if not p.free},
        "band_fluxes": band_fluxes,
        "band_fluxes_unit": "erg / (cm2 s)",
        "exp_em": np.asarray(expectation.project("Em").to_dense(copy=False).contents),
        "exp_bkg_em": np.asarray(expectation_bkg.project("Em").to_dense(copy=False).contents),
    }
    try:
        CACHE_FIT_DIR.mkdir(parents=True, exist_ok=True)
        with open(fit_cache_path, "wb") as f:
            pickle.dump(fit_payload, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"Risultato del fit salvato in {fit_cache_path}")
    except Exception as e:
        print("Salvataggio cache fit fallito:", type(e).__name__, e)

energy = fit_payload["energy"]
flux_best = fit_payload["flux_best"]
flux_comptt = fit_payload["flux_comptt"]
flux_tail = fit_payload["flux_tail"]
flux_lo = fit_payload["flux_lo"]
flux_hi = fit_payload["flux_hi"]
best = fit_payload["best"]
err = fit_payload["err"]
exp_em = fit_payload["exp_em"]
exp_bkg_em = fit_payload["exp_bkg_em"]

# Stampo il riepilogo del fit
print("\n=== compTT + powerlaw ===")
print("Parametri fissi:", fit_payload["fixed"])
print(f"kT_e  = {best['kt_1']:.2f} +/- {err['kt_1']:.2f} keV")
print(f"norm  = {best['norm_1']:.3e} +/- {err['norm_1']:.1e}")
print(f"K     = {best['K_2']:.3e} +/- {err['K_2']:.1e} ph / (cm2 s keV) al pivot")
print(f"index = {best['index_2']:.3f} +/- {err['index_2']:.3f}")
for (comp, band), (val, lo, hi) in fit_payload["band_fluxes"].items():
    print(f"Flusso {comp:7s} {band[0]:.0f}-{band[1]:.0f} keV = {val:.3e} [{lo:.3e}, {hi:.3e}] erg / (cm2 s)")

# Preparo gli assi energetici binnati e i conteggi per i plot successivi
binned_energy_edges = source_binned.binned_data.axes["Em"].edges.value
binned_energy = 0.5 * (binned_energy_edges[:-1] + binned_energy_edges[1:])

src_em = source_binned.binned_data.project("Em").to_dense(copy=False).contents
tot_em = data.data.project("Em").to_dense(copy=False).contents
total_model_em = exp_em + exp_bkg_em

# Imposto lo stile degli assi grigio scuro senza bordi in alto e a destra
col = "#3d3d3d"
plt.rcParams.update({
    "axes.edgecolor": col,
    "axes.labelcolor": col,
    "xtick.color": col,
    "ytick.color": col,
    "text.color": col,
    "axes.linewidth": 1.2,
})

# Plotto lo spettro fittato con le due componenti separate
fig, ax = plt.subplots(figsize=(6.5, 6))

dat_file_path = data_path_MAXIJ1820_hard / "model/MAXIJ1820_spec.dat"
dat_energies = []
dat_fluxes = []

with open(dat_file_path, "r") as f:
    for line in f:
        parts = line.strip().split()
        if len(parts) == 3 and parts[0] == "DP":
            dat_energies.append(float(parts[1]))
            dat_fluxes.append(float(parts[2]))

dat_energies = np.array(dat_energies)
dat_y = dat_energies * np.array(dat_fluxes)

ax.scatter(dat_energies, dat_y, color="black", s=6, zorder=4, label="MAXIJ1820_spec.dat")

fixed = fit_payload["fixed"]
fit_label = (
    "Best fit (compTT + PL)\n"
    rf"$kT_e$ = {best['kt_1']:.1f} ± {err['kt_1']:.1f} keV" "\n"
    rf"norm = {best['norm_1']:.2e} ± {err['norm_1']:.1e}" "\n"
    rf"$K$({fixed['piv_2']:.0f} keV) = {best['K_2']:.2e} ± {err['K_2']:.1e}" "\n"
    rf"$\Gamma_{{\rm tail}}$ = {-best['index_2']:.2f} ± {err['index_2']:.2f}" "\n"
    rf"$T_0$ = {fixed['t0_1']:g} keV, $\tau$ = {fixed['taup_1']:g} (fissi)"
)

ax.plot(energy, energy * flux_best, color="royalblue", lw=1.2, zorder=3, label=fit_label)
ax.fill_between(energy, energy * flux_lo, energy * flux_hi, alpha=0.25, color="royalblue", label="68% errors")
ax.plot(energy, energy * flux_comptt, color="crimson", ls="--", lw=1.5, label="compTT")
ax.plot(energy, energy * flux_tail, color="darkorange", ls=":", lw=1.8, label="Powerlaw")

ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("Energy (keV)", fontsize=14)
ax.set_ylabel(r"$E \frac{dN}{dE}$ (ph cm$^{-2}$ s$^{-1}$)", fontsize=14)
ax.set_xlim(99, 10000)
ax.set_ylim(float(np.min(dat_y[dat_y > 0])) * 0.85, 2)  # limite inferiore poco sotto il minimo dei punti neri

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.tick_params(axis="both", which="major", labelsize=12)

# Segno sull'asse x i confini dei bin energetici con piccole tacche blu, rivolte verso l'interno per non
# confonderle con quelle normali dell'asse. La x è in keV, la y in frazione dell'altezza del grafico (0 = asse)
ax.vlines(binned_energy_edges, 0, 0.025, transform=ax.get_xaxis_transform(), color="blue", lw=1.5, zorder=5, clip_on=False)
ax.legend(fontsize=8, loc="upper right", frameon=True, fancybox=True)

# ---------------------------------------------------------------------------------------------
# STUDIO DEI RESIDUI (blocco aggiunto): due pannelli sotto lo spettro, con lo stesso asse in energia
#   pannello 1: residui sui conteggi, (dati - modello) / sigma -> dice se il fit descrive i dati
#   pannello 2: rapporto .dat / best fit -> dice se il fit ritrova lo spettro messo nella simulazione
# ---------------------------------------------------------------------------------------------
from mpl_toolkits.axes_grid1 import make_axes_locatable

# Passo 1: calcolo i residui sui conteggi in ogni bin di energia misurata Em. Uso i conteggi totali
# (sorgente + fondo) perché sono quelli che entrano nella likelihood, sommati su Phi e PsiChi
res_counts = tot_em - total_model_em

# Passo 2: divido per l'errore atteso. I conteggi sono poissoniani, quindi la varianza attesa è uguale
# al modello e sigma = sqrt(modello). Un residuo di +3 vuol dire: dati sopra il modello di 3 sigma.
# Nota: qui il fondo nei dati è lo stesso usato come template, quindi non fluttua; sqrt(modello)
# sovrastima perciò la dispersione vera e i residui in sigma sono prudenti
res_sigma = np.zeros_like(res_counts, dtype=float)
np.divide(res_counts, np.sqrt(total_model_em), out=res_sigma, where=total_model_em > 0)

# Passo 3: riassumo i residui con chi2 = somma dei residui al quadrato. Se il modello fosse corretto
# varrebbe al massimo circa il numero di bin. È solo indicativo: il fit usa i bin in (Em, Phi, PsiChi)
chi2_em = float(np.sum(res_sigma**2))

'''# Passo 4: confronto il best fit con lo spettro vero della simulazione. Porto il best fit alle energie
# del .dat interpolando in scala logaritmica, dove lo spettro è quasi una retta, e faccio il rapporto
fit_at_dat = np.exp(np.interp(np.log(dat_energies), np.log(energy), np.log(flux_best)))
ratio_dat = np.array(dat_fluxes) / fit_at_dat'''

# Passo 5: stampo i valori numerici, per poterli leggere senza ricavarli dalla figura
print("\n=== Residui sui conteggi, per bin di Em ===")
for e_lo, e_hi, n_dat, n_mod, r in zip(binned_energy_edges[:-1], binned_energy_edges[1:], tot_em, total_model_em, res_sigma):
    print(f"{e_lo:7.0f}-{e_hi:7.0f} keV: dati = {n_dat:12.0f}  modello = {n_mod:14.1f}  residuo = {r:+6.2f} sigma")
print(f"chi2 = {chi2_em:.1f} su {res_sigma.size} bin di Em (indicativo)")

# Passo 6: aggancio i due pannelli sotto quello dello spettro. sharex=ax fa usare a tutti lo stesso asse x;
# allungo la figura perché il pannello principale resti leggibile
fig.set_size_inches(6.5, 9)
divider = make_axes_locatable(ax)
ax_res = divider.append_axes("bottom", size="28%", pad=0.12, sharex=ax)
'''ax_ratio = divider.append_axes("bottom", size="28%", pad=0.12, sharex=ax)'''

# Passo 7: disegno i residui in sigma. La barra orizzontale è la larghezza del bin, quella verticale vale 1
# per definizione; la fascia grigia è +-1 sigma, dove deve cadere circa il 68% dei punti se il modello è giusto.
# Il centro del bin è geometrico perché l'asse x è logaritmico
em_center = np.sqrt(binned_energy_edges[:-1] * binned_energy_edges[1:])
em_err = [em_center - binned_energy_edges[:-1], binned_energy_edges[1:] - em_center]
ax_res.axhspan(-1, 1, color="0.9", zorder=0)
ax_res.axhline(0, color=col, lw=1)
ax_res.errorbar(em_center, res_sigma, xerr=em_err, yerr=1, fmt="o", ms=4, lw=1, color="royalblue")
ax_res.set_ylabel("(bin - model) / $\\sigma$", fontsize=11)
res_max = 1.15 * (np.max(np.abs(res_sigma)) + 1)
ax_res.set_ylim(-res_max, res_max)  # limiti simmetrici: si vede subito se i residui stanno sopra o sotto zero

'''# Passo 8: disegno il rapporto .dat / best fit. Vale 1 dove il fit ritrova lo spettro vero, sopra 1 dove il
# fit è troppo basso, sotto 1 dove è troppo alto; la fascia blu è l'errore statistico al 68% del fit
ax_ratio.axhline(1, color=col, lw=1)
ax_ratio.fill_between(energy, flux_lo / flux_best, flux_hi / flux_best, alpha=0.25, color="royalblue", lw=0)
ax_ratio.scatter(dat_energies, ratio_dat, color="black", s=6, zorder=4)
ax_ratio.set_ylabel(".dat / best fit", fontsize=11)
ax_ratio.set_ylim(0, 1.15 * float(np.max(ratio_dat)))'''

# Passo 9: sistemo gli assi. Il nome dell'asse x resta solo sul pannello più in basso. Attenzione: nel pannello
# dei residui l'energia è quella misurata (Em), negli altri due è quella vera del fotone
ax.set_xlabel("")
ax.tick_params(axis="x", which="both", labelbottom=False)
# Scrivo numeri e nome dell'asse x sotto i residui, in MeV. I dati restano in keV: divido per 1000 solo le etichette.
# Oltre a 0.1, 1 e 10 MeV numero anche le tacche minori 2 e 5 di ogni decade, le altre restano senza numero
from matplotlib.ticker import FuncFormatter
ax_res.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x / 1000:g}"))
ax_res.xaxis.set_minor_formatter(FuncFormatter(lambda x, _: f"{x / 1000:g}" if f"{x:.0e}"[0] in "25" else ""))
ax_res.tick_params(axis="x", which="minor", labelsize=11)
ax_res.set_xlabel("Energy (MeV)", fontsize=14)
'''ax_ratio.set_xlabel("Energy (keV)", fontsize=14)'''
ax_res.spines["top"].set_visible(False)
ax_res.spines["right"].set_visible(False)
ax_res.tick_params(axis="both", which="major", labelsize=11)
fig.align_ylabels([ax, ax_res])
'''ax_ratio.set_xlabel("Energy (keV)", fontsize=14)
for a in (ax_res, ax_ratio):
    a.spines["top"].set_visible(False)
    a.spines["right"].set_visible(False)
    a.tick_params(axis="both", which="major", labelsize=11)
fig.align_ylabels([ax, ax_res, ax_ratio])'''
# ------------------------------------ fine blocco residui ------------------------------------

output_dir = Path("spectra_figures_60gg")
output_dir.mkdir(parents=True, exist_ok=True)
fig.savefig(output_dir / "comptt_powerlaw.png", dpi=200, bbox_inches="tight")
plt.close(fig)
log_step("Plot spettro fittato con componenti (comptt_powerlaw.png)")

# Plotto lo spettro convoluto con la risposta e i conteggi della sorgente
fig, ax = plt.subplots()
ax.stairs(exp_em, binned_energy_edges, color="royalblue", label="Best fit convolved with response")
ax.errorbar(binned_energy, exp_em, yerr=np.sqrt(exp_em), color="royalblue", linewidth=0, elinewidth=1)
ax.stairs(src_em, binned_energy_edges, color="black", ls=":", label="Source counts")
ax.errorbar(binned_energy, src_em, yerr=np.sqrt(src_em), color="black", linewidth=0, elinewidth=1)

ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("Energy (keV)")
ax.set_ylabel("Counts")
_ = ax.legend()
ax.figure.savefig(output_dir / "convolved_spectrum_vs_fit_comptt.png", dpi=200, bbox_inches="tight")
plt.close(fig)
log_step("Plot spettro convoluto vs sorgente (convolved_spectrum_vs_fit_comptt.png)")

# Plotto lo spettro convoluto più il fondo contro i conteggi totali
fig, ax = plt.subplots()
ax.stairs(total_model_em, binned_energy_edges, color="royalblue", label="Best fit convolved with response plus background")
ax.errorbar(binned_energy, total_model_em, yerr=np.sqrt(total_model_em), color="royalblue", linewidth=0, elinewidth=1)
ax.stairs(tot_em, binned_energy_edges, color="black", ls=":", label="Total counts")
ax.errorbar(binned_energy, tot_em, yerr=np.sqrt(tot_em), color="black", linewidth=0, elinewidth=1)

ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("Energy (keV)")
ax.set_ylabel("Counts")
ax.legend()
ax.figure.savefig(output_dir / "convolved_spectrum_vs_fit_with_background_comptt.png", dpi=200, bbox_inches="tight")
plt.close(fig)
log_step("Plot spettro convoluto + fondo vs totali (convolved_spectrum_vs_fit_with_background_comptt.png)")

elapsed = time.perf_counter() - t_start
minutes, seconds = divmod(elapsed, 60)
print(f"Tempo totale di esecuzione: {int(minutes)}m {seconds:.2f}s ({elapsed:.2f}s)")