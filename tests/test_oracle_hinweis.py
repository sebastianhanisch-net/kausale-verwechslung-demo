"""Orakel (ORACLE-PLAYBOOK): unabhängige Rechenwege für die exakte Bewertung im erweiterten Zustandsraum (Zelle, Hinweis).

* Aufzählung: alle Pfade eines kleinen Labyrinths mit kurzem Horizont, rekursiv, ohne Zustandsverteilungen.
* Monte Carlo: Läufe des Lerners mit seinem eigenen Hinweis (SplitMix64) gegen die exakte Rückgabe, und mit zufällig gesetztem Hinweis gegen die Rückgabe der gemittelten Politik (Eingriffstest).
* Jede Politik der Lerner ist eine Wahrscheinlichkeitsverteilung je Eingabe."""

import numpy as np
import pytest

import bewertung as B
import dagger as D
import kvv_algorithm as A
import kvv_constants as C
from kvv_rng import SplitMix64
from labyrinth import aus_waenden


def _aufzaehlen(lab, pi, T, hinweis):
    """Erwartete Rückgabe durch Aufzählung aller Pfade (Zelle, Hinweis, verbleibende Schritte); keine Zustandsverteilung."""
    def wert(s, h, rest):
        if rest == 0 or s == lab.ziel:
            return 0.0
        gesamt = 0.0
        for a in range(4):
            pa = pi[s, h, a]
            if pa == 0.0:
                continue
            for s2 in range(lab.n_zustaende):
                g = lab.P[s, a, s2]
                if g == 0.0:
                    continue
                r = 9.0 if s2 == lab.ziel else -1.0
                h2 = a if hinweis == C.LETZTE else T - rest + 1           # nach dem letzten Schritt (rest = 1) wird der Hinweis nicht mehr gelesen
                gesamt += pa * g * (r + wert(s2, h2, rest - 1))
        return gesamt
    return wert(lab.start, C.KEIN if hinweis == C.LETZTE else 0, T)


@pytest.mark.parametrize("hinweis", (C.LETZTE, C.ZAEHLER))
def test_exakte_rueckgabe_gleich_aufzaehlung_im_kleinen_labyrinth(hinweis):
    wand = np.array([[False, False, False], [False, True, False]])
    lab = aus_waenden(wand, 0.2)
    T = 5
    laeufe = [[(lab.start, 0), (lab.zustand((0, 0)), 1), (lab.zustand((0, 1)), 1)], [(lab.start, 0)]]
    trip = A.tripel(laeufe, hinweis)
    for art in ("Tabelle", "1-NN", "Baum"):
        pi = A.lerne_hinweis(lab, trip, art, 2, hinweis, True, T)
        assert A.rueckgabe_hinweis(lab, pi, T, hinweis) == pytest.approx(_aufzaehlen(lab, pi, T, hinweis), abs=1e-9), art


def _simuliere(inst, pi, hinweis, n, seed, zufall_hinweis=False):
    """n Läufe des Lerners allein mit SplitMix64: (mittlere Rückgabe, Standardfehler). `zufall_hinweis`: der Hinweis wird bei jedem Schritt gleichverteilt gesetzt (Eingriffstest)."""
    lab, rng = inst.lab, SplitMix64(seed)
    rueck = []
    for _ in range(n):
        s, letzte, r = lab.start, C.KEIN, 0.0
        for t in range(inst.T):
            if s == lab.ziel:
                break
            if zufall_hinweis:
                h = rng.below(4) if hinweis == C.LETZTE else rng.below(inst.T)
            else:
                h = letzte if hinweis == C.LETZTE else t
            a = rng.choice(pi[s, h])
            s2 = rng.choice(lab.P[s, a])
            r += 9.0 if s2 == lab.ziel else -1.0
            s, letzte = s2, a
        rueck.append(r)
    return float(np.mean(rueck)), float(np.std(rueck) / np.sqrt(n))


@pytest.mark.parametrize("hinweis", (C.LETZTE, C.ZAEHLER))
@pytest.mark.parametrize("art,tiefe", (("Tabelle", 0), ("1-NN", 0), ("Baum", 5)))
def test_rueckgabe_gegen_monte_carlo_mit_eigenem_hinweis(art, tiefe, hinweis):
    inst = D.baue_labyrinth(6, 22, 100003, 20)
    pi = A.lerne_hinweis(inst.lab, A.tripel(D.experten_laeufe(inst, 100003, 2), hinweis), art, tiefe, hinweis, True, inst.T)
    mittel, se = _simuliere(inst, pi, hinweis, 6000, 4711)
    assert abs(mittel - A.rueckgabe_hinweis(inst.lab, pi, inst.T, hinweis)) <= 5 * se + 0.02, (mittel, se)


@pytest.mark.parametrize("hinweis", (C.LETZTE, C.ZAEHLER))
@pytest.mark.parametrize("art,tiefe", (("Tabelle", 0), ("Baum", 5)))
def test_eingriffstest_gegen_monte_carlo_mit_zufaellig_gesetztem_hinweis(art, tiefe, hinweis):
    inst = D.baue_labyrinth(6, 22, 100003, 20)
    pi = A.lerne_hinweis(inst.lab, A.tripel(D.experten_laeufe(inst, 100003, 2), hinweis), art, tiefe, hinweis, True, inst.T)
    exakt = B.rueckgabe(inst.lab, A.politik_do(pi, hinweis), inst.T)
    mittel, se = _simuliere(inst, pi, hinweis, 6000, 4712, zufall_hinweis=True)
    assert abs(exakt - mittel) <= 5 * se + 0.02, (mittel, se, exakt)


def test_jede_politik_ist_eine_verteilung_je_eingabe():
    inst = D.baue_labyrinth(10, 22, 100005, 10)
    for hinweis in (C.LETZTE, C.ZAEHLER):
        for art, tiefe in (("Tabelle", 0), ("1-NN", 0), ("Baum", 3), ("Baum", 8)):
            for n in (1, 5, 55):
                trip = A.tripel(D.experten_laeufe(inst, 100005, n), hinweis)
                for mit in (False, True):
                    pi = A.lerne_hinweis(inst.lab, trip, art, tiefe, hinweis, mit, inst.T)
                    assert np.allclose(pi.sum(axis=2), 1.0) and (pi >= 0).all()


def test_die_gekuerzte_dagger_fassung_ohne_hinweis_gleicht_stueck_3_und_4():
    """DAgger ohne Hinweis (Runden 0, 1, 2, 5, 10) über 40 Labyrinthe, Tabelle, Rutschen 10 %: Regret 11,16 → 7,55 → 5,63 → 4,58 → 2,99 (README der Demos „DAgger“ und „Wie viele Demonstrationen reichen?“)."""
    welt = A.feste_welt(10, 22, 10, n_max=1)
    for hinweis in (C.LETZTE, C.ZAEHLER):
        runden = A.messe_dagger(welt, "Tabelle", 0, hinweis, False)
        mittel = {k: float(np.mean([r[k][1]["regret"] for r in runden])) for k in C.RUNDEN}
        assert [f"{mittel[k]:.2f}" for k in C.RUNDEN] == ["11.16", "7.55", "5.63", "4.58", "2.99"]
