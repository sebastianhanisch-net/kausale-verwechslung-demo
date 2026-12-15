"""Eigenschaften (ORACLE-PLAYBOOK §5, Schicht Eigenschaften): Aussagen, die für jede Instanz gelten müssen, an vielen Instanzen geprüft."""

import functools

import numpy as np
import pytest

import bewertung as B
import dagger as D
import kvv_algorithm as A
import kvv_constants as C
import kvv_evaluation as ev
from experte import einhot
from lerner import lerne

SEEDS = tuple(range(100000, 100012))
HINWEISE = (C.LETZTE, C.ZAEHLER)
ARTEN = (("Tabelle", 0), ("1-NN", 0), ("Baum", 3), ("Baum", 5), ("Baum", 8))


@functools.lru_cache(maxsize=None)
def _inst(seed, rutschen):
    return D.baue_labyrinth(10, 22, seed, rutschen)


def test_der_experte_hat_mit_jedem_hinweis_regret_null():
    """Eigenschaft 1: Die Politik des Experten ignoriert den Hinweis; sie hat in der erweiterten Bewertung Regret 0, auch im Eingriffstest."""
    for rutschen in (0, 10, 20):
        for seed in SEEDS:
            inst = _inst(seed, rutschen)
            for h in HINWEISE:
                pi = np.repeat(einhot(inst.aktion)[:, None, :], A.n_hinweise(h, inst.T), axis=1)
                r = A.auswerten(inst, pi, h)
                assert r["regret"] == pytest.approx(0.0, abs=1e-9) and r["regret_do"] == pytest.approx(0.0, abs=1e-9) and r["emp"] == 0.0


def test_der_lerner_ohne_hinweis_ist_der_lerner_der_stuecke_1_bis_4():
    """Eigenschaft 2: K0 (ohne Hinweis) hat denselben Regret wie die gemeinsamen Lerner mit `bewerte`, für beide Hinweisarten (der Hinweis ist ohne Wirkung)."""
    for rutschen in (0, 10):
        for seed in SEEDS[:8]:
            inst = _inst(seed, rutschen)
            laeufe = D.experten_laeufe(inst, seed, 3)
            for art, tiefe in ARTEN:
                ref = B.bewerte(inst.lab, lerne(inst.lab, [p for l in laeufe for p in l], art, tiefe), inst.aktion, inst.experte, inst.T).regret
                for h in HINWEISE:
                    r = A.auswerten(inst, A.lerne_hinweis(inst.lab, A.tripel(laeufe, h), art, tiefe, h, False, inst.T), h)
                    assert r["regret"] == pytest.approx(ref, abs=1e-9) and r["regret_do"] == pytest.approx(ref, abs=1e-9) and r["emp"] == 0.0, (seed, art, h)


def test_k0_ist_fuer_beide_hinweisarten_gleich():
    welt = A.feste_welt(10, 22, 10, seeds=SEEDS, n_max=8)
    for art, tiefe in ARTEN:
        a = A.messe(welt, art, tiefe, C.LETZTE, 8, "K0")
        b = A.messe(welt, art, tiefe, C.ZAEHLER, 8, "K0")
        assert [x["regret"] for x in a] == pytest.approx([x["regret"] for x in b], abs=1e-9) and [x["etiketten"] for x in a] == [x["etiketten"] for x in b]


def test_iv4_macht_die_tabelle_unabhaengig_vom_hinweis_und_gleich_k0():
    """Eigenschaft 3: Mit allen Hinweisen zu jedem besuchten Feld (alle vier Aktionen bzw. alle Schrittzahlen) kennt die Tabelle jede Eingabe und wählt auf besuchten Feldern die Expertenaktion
    (alle Etiketten sind Expertenaktionen der Zelle); ihre Politik gleicht auf den vier echten Hinweisen der von K0, und der Regret ist der von K0."""
    for rutschen in (0, 10):
        for seed in SEEDS[:6]:
            inst = _inst(seed, rutschen)
            laeufe = D.experten_laeufe(inst, seed, 3)
            for h in HINWEISE:
                trip = A.tripel(laeufe, h)
                trip = trip + A.interventionen(inst, trip, seed, True, h)
                pi1 = A.lerne_hinweis(inst.lab, trip, "Tabelle", 0, h, True, inst.T)
                pi0 = A.lerne_hinweis(inst.lab, trip, "Tabelle", 0, h, False, inst.T)
                echt = slice(0, 4) if h == C.LETZTE else slice(0, inst.T)
                assert np.array_equal(pi1[:, echt], pi0[:, echt])
                k0 = A.auswerten(inst, A.lerne_hinweis(inst.lab, A.tripel(laeufe, h), "Tabelle", 0, h, False, inst.T), h)
                assert A.auswerten(inst, pi1, h)["regret"] == pytest.approx(k0["regret"], abs=1e-9)


def test_die_do_politik_ist_markow_auf_dem_feld_und_ihr_regret_der_der_gemittelten_politik():
    """Eigenschaft 4."""
    for seed in SEEDS[:6]:
        inst = _inst(seed, 10)
        laeufe = D.experten_laeufe(inst, seed, 3)
        for art, tiefe in ARTEN:
            for h in HINWEISE:
                pi = A.lerne_hinweis(inst.lab, A.tripel(laeufe, h), art, tiefe, h, True, inst.T)
                bar = A.politik_do(pi, h)
                assert bar.shape == (inst.lab.n_zustaende, 4) and np.allclose(bar.sum(axis=1), 1.0)
                assert A.auswerten(inst, pi, h)["regret_do"] == pytest.approx(B.bewerte(inst.lab, bar, inst.aktion, inst.experte, inst.T).regret, abs=1e-9)


def test_ohne_rutschen_hat_die_tabelle_regret_null_aber_im_eingriffstest_nicht():
    """Eigenschaft 5: ohne Rutschen bleibt der Schaden unsichtbar (der Lerner steht immer auf einer gesehenen Eingabe), der Eingriffstest zeigt ihn; die Zahl der Labyrinthe, in denen er mehr als 1 beträgt, steht in der README."""
    welt = A.feste_welt(10, 22, 0, n_max=3)
    for h in HINWEISE:
        r = A.messe(welt, "Tabelle", 0, h, 3, "K1")
        assert all(abs(x["regret"]) < 1e-9 for x in r)
        assert sum(x["regret_do"] > 1.0 for x in r) == len(r) and min(x["regret_do"] for x in r) > 1.0


def test_empfindlichkeit_liegt_zwischen_null_und_eins_und_ist_ohne_hinweis_null():
    for seed in SEEDS[:6]:
        inst = _inst(seed, 10)
        laeufe = D.experten_laeufe(inst, seed, 3)
        for art, tiefe in ARTEN:
            for h in HINWEISE:
                e1 = A.auswerten(inst, A.lerne_hinweis(inst.lab, A.tripel(laeufe, h), art, tiefe, h, True, inst.T), h)["emp"]
                e0 = A.auswerten(inst, A.lerne_hinweis(inst.lab, A.tripel(laeufe, h), art, tiefe, h, False, inst.T), h)["emp"]
                assert 0.0 <= e1 <= 1.0 and e0 == 0.0


def test_im_gleichschritt_ist_der_hinweis_der_demos_die_vorherige_aktion_bzw_der_schritt():
    for seed in SEEDS:
        inst = _inst(seed, 10)
        for lauf in D.experten_laeufe(inst, seed, 5):
            for h in HINWEISE:
                trip = A.tripel([lauf], h)
                assert [(s, a) for s, _l, a in trip] == lauf
                assert [l for _s, l, _a in trip] == ([C.KEIN] + [a for _s, a in lauf[:-1]] if h == C.LETZTE else list(range(len(lauf))))


def test_ohne_rutschen_gehoert_zu_jeder_schrittzahl_genau_ein_feld_mit_einer_aktion():
    """Ohne Rutschen läuft der Experte jedes Mal denselben Weg: Bei der Schrittzahl gehört zu jedem t genau ein Feld mit einer Aktion."""
    for seed in SEEDS:
        inst = _inst(seed, 0)
        laeufe = D.experten_laeufe(inst, seed, 4)
        assert all(l == laeufe[0] for l in laeufe)
        trip = A.tripel(laeufe, C.ZAEHLER)
        je_t = {}
        for s, t, a in trip:
            je_t.setdefault(t, set()).add((s, a))
        assert all(len(v) == 1 for v in je_t.values())


def test_die_trefferquote_auf_den_eigenen_daten_ist_bei_der_tabelle_eins():
    for seed in SEEDS[:6]:
        inst = _inst(seed, 10)
        for h in HINWEISE:
            trip = A.tripel(D.experten_laeufe(inst, seed, 3), h)
            pi = A.lerne_hinweis(inst.lab, trip, "Tabelle", 0, h, True, inst.T)
            assert A.trefferquote_daten(trip, pi) == pytest.approx(1.0, abs=1e-12)


def test_dagger_runde_0_ist_verhaltensklonen_mit_einem_lauf():
    for seed in (100000, 100003, 100011):
        inst = _inst(seed, 10)
        for h in HINWEISE:
            for mit in (False, True):
                r0 = A.dagger_hinweis(inst, seed, "Baum", 5, 2, h, mit)[0]
                trip = A.tripel(D.experten_laeufe(inst, seed, 1), h)
                ref = A.auswerten(inst, A.lerne_hinweis(inst.lab, trip, "Baum", 5, h, mit, inst.T), h)
                assert r0[1] == ref and r0[2] == len(trip)


def test_dagger_etiketten_wachsen_mit_den_runden():
    inst = _inst(100003, 10)
    for h in HINWEISE:
        runde = A.dagger_hinweis(inst, 100003, "Tabelle", 0, 5, h, True)
        assert [r[0] for r in runde] == list(range(6)) and all(a[2] < b[2] for a, b in zip(runde, runde[1:]))


def test_analyse_ohne_hinweis_ist_k0_und_mit_hinweis_stimmt_mit_der_messung_ueberein():
    s = ev.Settings(groesse=10, regal=22, seed=100003, rutschen=10, n=3, lerner=0, hinweis=C.LETZTE)
    a = ev.analysiere(s)
    inst = _inst(100003, 10)
    mess = A.messe([(100003, inst, D.experten_laeufe(inst, 100003, 3))], "Tabelle", 0, C.LETZTE, 3, "K1")[0]
    assert a.r1["regret"] == pytest.approx(mess["regret"], abs=1e-12) and a.r1["regret_do"] == pytest.approx(mess["regret_do"], abs=1e-12)
    ohne = ev.analysiere(ev.Settings(groesse=10, regal=22, seed=100003, rutschen=10, n=3, lerner=0, hinweis=C.OHNE))
    assert ohne.r1 == ohne.r0 == a.r0 and np.array_equal(ohne.pi0, ohne.pi1)
