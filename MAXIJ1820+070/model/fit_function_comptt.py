import os

import astropy.units as u
from astromodels import Powerlaw

# XSPEC è installato nell'ambiente conda "cosipy": l'attivazione dell'ambiente imposta HEADAS
if "HEADAS" not in os.environ:
    raise RuntimeError(
        "HEADAS non è definita, quindi XSPEC non è utilizzabile. "
        "Attiva l'ambiente prima di lanciare lo script: conda activate cosipy"
    )

from astromodels.xspec.factory import XS_compTT


def comptt_power_model(
    kT_e=50.0 * u.keV,
    norm=0.1,
    T_0=0.1 * u.keV,
    tau=1.0,
    approx=1.0,
    redshift=0.0,
    index=-2.1,
    K=1.0e-5 / u.cm / u.cm / u.s / u.keV,
    piv=500.0 * u.keV,
):
    comptt = XS_compTT()  # creo la componente di Comptonizzazione termica di XSPEC (Titarchuk 1994)
    tail = Powerlaw()  # creo la componente a legge di potenza per la coda ad alta energia

    # --- compTT: parametri fissi (in astromodels partono tutti liberi, quindi li blocco esplicitamente) ---
    comptt.redshift.value = redshift  # sorgente galattica
    comptt.redshift.free = False

    comptt.t0.value = T_0.to_value(u.keV)  # temperatura dei fotoni seme (Wien), fissata a 0.1 keV
    comptt.t0.free = False

    comptt.taup.value = tau  # profondità ottica del plasma, fissata a 1 (degenere con kT_e)
    comptt.taup.free = False

    comptt.approx.value = approx  # geometria: <= 1 disco, > 1 sfera; deve restare sempre fisso
    comptt.approx.free = False

    # --- compTT: parametri liberi ---
    comptt.kt.value = kT_e.to_value(u.keV)  # temperatura elettronica iniziale (keV)
    comptt.kt.min_value = 10.0  # imposto il limite inferiore per kT_e (keV)
    comptt.kt.max_value = 200.0  # imposto il limite superiore per kT_e (keV)
    comptt.kt.delta = 2.0  # imposto il passo iniziale per kT_e
    comptt.kt.free = True

    comptt.norm.value = norm  # normalizzazione di compTT (convenzione XSPEC, non è un flusso)
    comptt.norm.min_value = 1e-6  # limite inferiore strettamente positivo
    comptt.norm.max_value = 100.0
    comptt.norm.delta = 0.01
    comptt.norm.free = True

    # --- powerlaw: coda ad alta energia ---
    tail.piv.value = piv.to_value(u.keV)  # pivot a 500 keV, dove la coda domina
    tail.piv.unit = u.keV
    tail.piv.free = False

    tail.K.unit = K.unit  # assegno l'unità di misura alla normalizzazione
    tail.K.value = K.value  # flusso differenziale iniziale della coda a 500 keV
    tail.K.min_value = 1e-15  # limite inferiore strettamente positivo
    tail.K.max_value = 1e-3
    tail.K.free = True

    tail.index.value = index  # indice iniziale (negativo nella convenzione di astromodels)
    tail.index.min_value = -4.0
    tail.index.max_value = -1.0
    tail.index.delta = 0.05
    tail.index.free = True  # metti False (con index=-2.09) se la coda risulta poco vincolata

    # Nel modello composto: suffisso _1 = compTT, suffisso _2 = powerlaw
    return comptt + tail
