"""Randfälle (DEMO-PLAYBOOK §1d): die Ecken des Reglerraums und kleine, degenerierte Eingaben."""

import itertools

import numpy as np
import pytest

import dagger as D
import kvv_algorithm as A
import kvv_constants as C
import kvv_evaluation as ev
from labyrinth import aus_waenden


@pytest.mark.parametrize("groesse,regal,rutschen,n", list(itertools.product((C.GROESSE_MIN, C.GROESSE_MAX), (C.REGAL_MIN, C.REGAL_MAX), (0, C.RUTSCHEN_MAX), (C.N_MIN, C.N_MAX))))
def test_jede_ecke_des_reglerraums_laeuft_durch(groesse, regal, rutschen, n):
    for lerner, hinweis in ((0, C.LETZTE), (C.LERNER_MAX, C.ZAEHLER), (1, C.ZAEHLER), (2, C.OHNE)):
        a = ev.analysiere(ev.Settings(groesse, regal, 1, rutschen, n, lerner, hinweis, C.GEWICHT_MAX))
        for r in (a.r0, a.r1):
            assert np.isfinite(r["regret"]) and np.isfinite(r["regret_do"]) and 0.0 <= r["emp"] <= 1.0
        assert len(a.laeufe) == n and a.besuche.min() >= 0.0 and (0 < len(a.spur) <= a.inst.T) and a.etiketten >= n


def test_viele_seeds_im_kleinsten_raster():
    for seed in range(40):
        for hinweis in (C.LETZTE, C.ZAEHLER):
            a = ev.analysiere(ev.Settings(C.GROESSE_MIN, 35, seed, 20, 3, 3, hinweis))
            assert a.inst.lab.n_zustaende >= 2 and np.isfinite(a.r1["regret"])


def test_ein_labyrinth_ein_lauf_alle_bedingungen_und_eingriffe():
    welt = A.feste_welt(6, 22, 10, seeds=(100000,), n_max=1)
    for hinweis in (C.LETZTE, C.ZAEHLER):
        for kond, extra in (("K0", None), ("K1", None), ("K2", None), ("K1", "iv1"), ("K1", "iv4")):
            r = A.messe(welt, "Baum", 3, hinweis, 1, kond, 1.0, extra)
            assert len(r) == 1 and np.isfinite(r[0]["regret"]) and r[0]["etiketten"] > 0
        assert len(A.messe_dagger(welt, "Tabelle", 0, hinweis, True, runden=1)[0]) == 2
        assert len(A.messe_frisch(welt, "Tabelle", 0, hinweis, 1, "K1")) == 1


def test_leere_daten_geben_die_gleichverteilung():
    lab = aus_waenden(np.zeros((1, 4), dtype=bool), 0.0)
    for hinweis in (C.LETZTE, C.ZAEHLER):
        for art in ("Tabelle", "1-NN", "Baum"):
            pi = A.lerne_hinweis(lab, [], art, 3, hinweis, True, 4)
            assert np.allclose(pi, 0.25)


def test_unbekannter_lerner_wirft():
    lab = aus_waenden(np.zeros((1, 4), dtype=bool), 0.0)
    with pytest.raises(ValueError):
        A.lerne_hinweis(lab, [(0, 4, 1)], "Wald", 3, C.LETZTE, True, 4)


def test_die_instanz_hat_immer_ein_erreichbares_ziel_und_der_experte_erreicht_es():
    for seed in (0, 1, 999999):
        inst = D.baue_labyrinth(C.GROESSE_MAX, C.REGAL_MAX, seed, 0)
        assert inst.lab.ziel != inst.lab.start and len(D.experten_laeufe(inst, seed, 1)[0]) <= inst.T


def test_k2_bei_einem_lauf_ohne_zufallshinweise_mit_nur_dem_start():
    welt = A.feste_welt(4, 10, 0, seeds=(0, 1, 2), n_max=1)
    for _seed, inst, laeufe in welt:
        trip = A.tripel(laeufe, C.LETZTE)
        assert A.platzhalter(trip, 0, C.LETZTE, inst.T)[0][1] == C.KEIN


def test_gewicht_aendert_nur_den_1nn_mit_hinweis():
    welt = A.feste_welt(10, 22, 10, seeds=(100000, 100001, 100002), n_max=3)
    for hinweis in (C.LETZTE, C.ZAEHLER):
        for art, tiefe in (("Tabelle", 0), ("Baum", 5)):
            a = A.messe(welt, art, tiefe, hinweis, 3, "K1", 0.1)
            b = A.messe(welt, art, tiefe, hinweis, 3, "K1", 10.0)
            assert [x["regret"] for x in a] == [x["regret"] for x in b]
    unterschied = [A.messe(welt, "1-NN", 0, C.ZAEHLER, 3, "K1", w)[0]["regret"] for w in (0.1, 10.0)]
    assert unterschied[0] != unterschied[1]
