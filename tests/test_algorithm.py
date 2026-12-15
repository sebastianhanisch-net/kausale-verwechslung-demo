"""Kern gegen Handrechnung (DEMO-PLAYBOOK §1b, §5): der Gang aus drei Feldern mit Brüchen, unabhängig vom Kern gerechnet, dazu die Bausteine (Tripel, Platzhalter, Eingriffe, Lerner mit Hinweis)."""

from fractions import Fraction as F

import numpy as np
import pytest

import bewertung as B
import dagger as D
import kvv_algorithm as A
import kvv_constants as C
from experte import einhot, experten_politik
from labyrinth import aus_waenden, neues_labyrinth
from lerner import lerne

N_, O_, S_, W_ = range(4)
P_RUTSCH = F(1, 10)
T_GANG = 4
ZIEL = 2
SCHRITT = {N_: 0, O_: 1, S_: 0, W_: -1}     # im Gang bewegen nur Osten und Westen


# --- unabhängige exakte Rechnung mit Brüchen (kein Code aus dem Kern) ------------------------------------------------------------------------

def uebergang(c, a):
    """(Wahrscheinlichkeit, neues Feld, Belohnung) für Aktion a auf Feld c des Gangs; das Ziel ist absorbierend ohne Belohnung."""
    if c == ZIEL:
        return [(F(1), ZIEL, F(0))]
    aus = []
    for richtung, g in ((a, 1 - P_RUTSCH), ((a + 1) % 4, P_RUTSCH / 2), ((a - 1) % 4, P_RUTSCH / 2)):
        neu = c + SCHRITT[richtung]
        if not 0 <= neu <= ZIEL:
            neu = c
        aus.append((g, neu, F(9) if neu == ZIEL else F(-1)))
    return aus


def rueckgabe_bruch(politik, hinweis):
    """Erwartete Rückgabe über T Schritte; politik(feld, h) -> {Aktion: Wahrscheinlichkeit}; hinweis 'keiner', 'letzte' oder 'uhr' (Verteilung über (Feld, Hinweis))."""
    d = {(0, None if hinweis != "uhr" else 0): F(1)}
    j = F(0)
    for t in range(T_GANG):
        neu = {}
        for (c, h), m in d.items():
            for a, pa in politik(c, h).items():
                for g, c2, r in uebergang(c, a):
                    j += m * pa * g * r
                    h2 = {"keiner": None, "letzte": a, "uhr": t + 1}[hinweis]
                    neu[(c2, h2)] = neu.get((c2, h2), F(0)) + m * pa * g
        d = neu
    return j


def tabelle_bruch(daten, hinweis):
    """Tabelle: Mehrheitsaktion der gesehenen Eingabe, sonst 1/4 je Aktion; `daten` = [((Feld, Hinweis), Aktion)]."""
    gesehen = {}
    for e, a in daten:
        gesehen.setdefault(e, []).append(a)

    def pol(c, h):
        e = (c, h if hinweis != "keiner" else None)
        if e in gesehen:
            return {max(set(gesehen[e]), key=gesehen[e].count): F(1)}
        return {a: F(1, 4) for a in range(4)}
    return pol


EXPERTE = lambda c, h: {O_: F(1)}                                        # noqa: E731
J_STERN = rueckgabe_bruch(EXPERTE, "keiner")
LAUF = [(0, O_), (1, O_)]                                                # ein Lauf des Experten ohne Rutscher
LETZTE = tabelle_bruch([((0, None), O_), ((1, O_), O_)], "letzte")       # Start mit „keine“ (None), Mitte mit Hinweis Osten
UHR = tabelle_bruch([((0, 0), O_), ((1, 1), O_)], "uhr")
OHNE = tabelle_bruch([((c, None), a) for c, a in LAUF], "keiner")


def _instanz():
    """Der Gang als Instanz des Kerns (Horizont 4, Experte durch Value Iteration)."""
    lab = aus_waenden(np.zeros((1, 3), dtype=bool), 0.1)
    aktion = experten_politik(lab)
    return D.Instanz(lab, T_GANG, aktion, einhot(aktion))


def test_der_gang_hat_die_rueckgabe_1549_durch_200_von_hand():
    """Von Hand: V_k(Mitte) = 8 + 0,1 V_(k-1)(Mitte), V_k(Start) = -1 + 0,9 V_(k-1)(Mitte) + 0,1 V_(k-1)(Start); damit V_1 = 8, V_2 = 8,8, V_3 = 8,88 in der Mitte, 6,1 und 7,53 am Start, J* = V_4(Start) = 7,745."""
    m = [F(0)]
    s = [F(0)]
    for _ in range(4):
        m.append(F(8) + F(1, 10) * m[-1])
        s.append(F(-1) + F(9, 10) * m[-2] + F(1, 10) * s[-1])
    assert m[1:4] == [F(8), F(88, 10), F(888, 100)] and s[2:5] == [F(61, 10), F(753, 100), F(1549, 200)]
    assert J_STERN == F(1549, 200) == s[4]
    inst = _instanz()
    assert list(inst.aktion[:2]) == [O_, O_] and B.rueckgabe(inst.lab, inst.experte, T_GANG) == pytest.approx(float(F(1549, 200)), abs=1e-12)


def test_ohne_hinweis_ist_die_tabelle_der_experte_und_der_regret_null():
    assert rueckgabe_bruch(OHNE, "keiner") == J_STERN
    inst = _instanz()
    pi = A.lerne_hinweis(inst.lab, A.tripel([LAUF], C.LETZTE), "Tabelle", 0, C.LETZTE, False, T_GANG)
    assert A.auswerten(inst, pi, C.LETZTE)["regret"] == pytest.approx(0.0, abs=1e-12)


def test_w_von_hand_und_regret_der_letzten_aktion_20577_durch_32000():
    """Der Regret entsteht nur, wenn im ersten Schritt gerutscht wird (1/10): dann ist (Start, Osten) nie gesehen. W = Wert der Tabelle dort mit drei Schritten übrig, von Hand mit
    m_k (Mitte, Hinweis Osten: gesehen, Aktion Osten), u_k (Mitte mit anderem Hinweis: gleichverteilt) und a_k (Start: immer gleichverteilt)."""
    p, h = F(1, 20), F(1, 2)
    m = {0: F(0)}
    u = {0: F(0)}
    a = {0: F(0)}
    for k in (1, 2, 3):
        m[k] = F(8) + F(1, 10) * m[k - 1]
        # Mitte, gleichverteilt: Osten (9/10 Ziel, sonst stehen mit Hinweis Osten), Norden und Süden (je 1/20 Ziel, 1/20 zurück zum Start, 9/10 stehen), Westen (9/10 zurück, 1/10 stehen)
        osten = F(9, 10) * 9 + F(1, 10) * (-1 + m[k - 1])
        quer = p * 9 + p * (-1 + a[k - 1]) + F(9, 10) * (-1 + u[k - 1])
        westen = F(9, 10) * (-1 + a[k - 1]) + F(1, 10) * (-1 + u[k - 1])
        u[k] = (osten + 2 * quer + westen) / 4
        # Start, gleichverteilt: Osten (9/10 zur Mitte mit Hinweis Osten), Norden und Süden (je 1/20 zur Mitte mit anderem Hinweis, sonst stehen), Westen (steht)
        a[k] = -1 + (F(9, 10) * m[k - 1] + F(1, 10) * a[k - 1]) / 4 + 2 * (p * u[k - 1] + F(19, 20) * a[k - 1]) / 4 + a[k - 1] / 4
    assert (m[1], m[2]) == (8, F(44, 5)) and (u[1], u[2]) == (F(3, 2), F(173, 80)) and (a[1], a[2]) == (-1, F(7, 80))
    assert a[3] == F(3519, 3200)
    v3 = F(753, 100)
    assert F(1, 10) * (v3 - a[3]) == F(20577, 32000)
    assert J_STERN - rueckgabe_bruch(LETZTE, "letzte") == F(20577, 32000)       # die Rechnung mit Zustandsverteilung stimmt mit der Zerlegung überein
    inst = _instanz()
    pi = A.lerne_hinweis(inst.lab, A.tripel([LAUF], C.LETZTE), "Tabelle", 0, C.LETZTE, True, T_GANG)
    assert A.auswerten(inst, pi, C.LETZTE)["regret"] == pytest.approx(float(F(20577, 32000)), abs=1e-12)
    assert float(F(20577, 32000)) == pytest.approx(0.6430, abs=5e-5)


def test_regret_des_schrittzaehlers_2429_durch_1600_und_im_eingriffstest_8_1002():
    assert J_STERN - rueckgabe_bruch(UHR, "uhr") == F(2429, 1600)
    inst = _instanz()
    pi = A.lerne_hinweis(inst.lab, A.tripel([LAUF], C.ZAEHLER), "Tabelle", 0, C.ZAEHLER, True, T_GANG)
    r = A.auswerten(inst, pi, C.ZAEHLER)
    assert r["regret"] == pytest.approx(float(F(2429, 1600)), abs=1e-12) and float(F(2429, 1600)) == pytest.approx(1.5181, abs=5e-5)

    def zufall_letzte(c, h):
        mix = {a: F(0) for a in range(4)}
        for l in range(4):
            for a, pa in LETZTE(c, l).items():
                mix[a] += pa / 4
        return mix

    j_do = rueckgabe_bruch(zufall_letzte, "keiner")
    assert float(J_STERN - j_do) == pytest.approx(8.100176, abs=5e-7) and j_do == F(-3637, 10240)
    pi_l = A.lerne_hinweis(inst.lab, A.tripel([LAUF], C.LETZTE), "Tabelle", 0, C.LETZTE, True, T_GANG)
    assert A.auswerten(inst, pi_l, C.LETZTE)["regret_do"] == pytest.approx(float(J_STERN - j_do), abs=1e-12)


# --- Bausteine ---------------------------------------------------------------------------------------------------------------------------------

def test_tripel_hinweis_ist_die_vorherige_aktion_bzw_der_schritt():
    laeufe = [[(5, 1), (6, 1), (7, 2)], [(5, 0)]]
    assert A.tripel(laeufe, C.LETZTE) == [(5, 4, 1), (6, 1, 1), (7, 1, 2), (5, 4, 0)]
    assert A.tripel(laeufe, C.ZAEHLER) == [(5, 0, 1), (6, 1, 1), (7, 2, 2), (5, 0, 0)]
    assert A.tripel(laeufe, C.OHNE) == [(5, 0, 1), (6, 0, 1), (7, 0, 2), (5, 0, 0)]


def test_platzhalter_aendert_nur_den_hinweis_und_ist_reproduzierbar():
    inst = D.baue_labyrinth(10, 22, 100003, 10)
    laeufe = D.experten_laeufe(inst, 100003, 5)
    for h, hoechstens in ((C.LETZTE, 3), (C.ZAEHLER, inst.T - 1)):
        trip = A.tripel(laeufe, h)
        k2 = A.platzhalter(trip, 100003, h, inst.T)
        assert [(s, a) for s, _l, a in k2] == [(s, a) for s, _l, a in trip] and k2 == A.platzhalter(trip, 100003, h, inst.T)
        assert all(0 <= l <= hoechstens for (_s, l, _a), (_s2, l0, _a2) in zip(k2, trip) if l0 != C.KEIN)
        assert [l for _s, l, _a in k2] != [l for _s, l, _a in trip]
    start = [x for x in A.platzhalter(A.tripel(laeufe, C.LETZTE), 100003, C.LETZTE, inst.T) if x[0] == inst.lab.start and x[1] == C.KEIN]
    assert len(start) >= 5                                                  # das „keine“ am Start bleibt in jedem der fünf Läufe


def test_eingriffe_zaehlen_etiketten_und_beschriften_mit_der_expertenaktion():
    inst = D.baue_labyrinth(10, 22, 100003, 10)
    laeufe = D.experten_laeufe(inst, 100003, 3)
    zellen = sorted({s for lauf_ in laeufe for s, _a in lauf_})
    for h, werte in ((C.LETZTE, 4), (C.ZAEHLER, inst.T)):
        trip = A.tripel(laeufe, h)
        iv4 = A.interventionen(inst, trip, 100003, True, h)
        assert len(iv4) == werte * len(zellen) and {(s, l) for s, l, _a in iv4} == {(s, l) for s in zellen for l in range(werte)}
        iv1 = A.interventionen(inst, trip, 100003, False, h)
        assert len(iv1) == len(trip) and all(0 <= l < werte for _s, l, _a in iv1) and [s for s, _l, _a in iv1] == [s for s, _l, _a in trip]
        assert all(a == int(inst.aktion[s]) for s, _l, a in iv1 + iv4)


def test_tabelle_mit_hinweis_eine_ungesehene_eingabe_wird_gleichverteilt():
    lab = aus_waenden(np.zeros((1, 4), dtype=bool), 0.0)
    trip = [(0, C.KEIN, 1), (1, 1, 1), (2, 1, 1)]
    pi = A.lerne_hinweis(lab, trip, "Tabelle", 0, C.LETZTE, True, 4)
    assert pi.shape == (4, 5, 4) and list(pi[1, 1]) == [0, 1, 0, 0] and list(pi[0, 4]) == [0, 1, 0, 0]
    assert list(pi[1, 3]) == [0.25] * 4 and list(pi[0, 1]) == [0.25] * 4        # (Mitte, Hinweis Westen) und (Start, Hinweis Osten) nie gesehen


def test_ohne_hinweis_ist_die_politik_fuer_jeden_hinweis_gleich_und_die_der_gemeinsamen_lerner():
    inst = D.baue_labyrinth(10, 22, 100003, 10)
    laeufe = D.experten_laeufe(inst, 100003, 3)
    paare = [p for l in laeufe for p in l]
    for art, tiefe in (("Tabelle", 0), ("1-NN", 0), ("Baum", 5)):
        for h in (C.LETZTE, C.ZAEHLER):
            pi = A.lerne_hinweis(inst.lab, A.tripel(laeufe, h), art, tiefe, h, False, inst.T)
            ref = lerne(inst.lab, paare, art, tiefe)
            assert pi.shape == (inst.lab.n_zustaende, A.n_hinweise(h, inst.T), 4) and all(np.array_equal(pi[:, k], ref) for k in range(pi.shape[1]))


def test_1nn_abstand_mit_gewicht_des_hinweises_von_hand():
    """Zellen 0 und 1 im Gang. Daten: (Start, keine) → Norden, (Mitte, Osten) → Westen. Gesucht: (Start, Osten), nie gesehen. Abstand zu (Start, keine) = 0 + w, zu (Mitte, Osten) = 1 + 0."""
    lab = aus_waenden(np.zeros((1, 4), dtype=bool), 0.0)
    trip = [(0, C.KEIN, N_), (1, O_, W_)]
    wahl = lambda w: int(np.argmax(A.lerne_hinweis(lab, trip, "1-NN", 0, C.LETZTE, True, 4, w)[0, O_]))      # noqa: E731
    assert wahl(0.5) == N_ and wahl(3.0) == W_ and wahl(1.0) == N_             # bei Gleichstand (1 gegen 1) das erste Paar: (Start, keine)


def test_1nn_abstand_beim_schrittzaehler_von_hand():
    """Daten: (Start, t = 0) → Norden, (Mitte, t = 1) → Westen. Gesucht: (Start, t = 2): Abstand zu (Start, 0) = 0 + 2w, zu (Mitte, 1) = 1 + w."""
    lab = aus_waenden(np.zeros((1, 4), dtype=bool), 0.0)
    trip = [(0, 0, N_), (1, 1, W_)]
    wahl = lambda w: int(np.argmax(A.lerne_hinweis(lab, trip, "1-NN", 0, C.ZAEHLER, True, 6, w)[0, 2]))        # noqa: E731
    assert wahl(0.1) == N_ and wahl(3.0) == W_ and wahl(1.0) == N_             # Gleichstand bei w = 1 (2 gegen 2): das erste Paar


def test_baum_waehlt_bei_gleichem_gewinn_das_erste_merkmal():
    X = np.array([[0.0, 0.0], [1.0, 1.0], [0.0, 0.0], [1.0, 1.0]])
    y = np.array([0, 1, 0, 1])
    baum = A.baum_k(X, y, 1)
    assert baum[0] == "knoten" and baum[1] == 0 and baum[2] == 0.0 and baum[3] == ("blatt", 0) and baum[4] == ("blatt", 1)
    X2 = np.array([[0.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 1.0]])             # nur das zweite Merkmal trennt
    assert A.baum_k(X2, y, 1)[1] == 1


def test_baum_vorhersagen_aller_zeilen_gleich_dem_einzelnen_aufruf():
    rng = np.random.default_rng(3)
    for _ in range(20):
        X = rng.integers(0, 5, size=(40, 6)).astype(float)
        y = rng.integers(0, 4, size=40)
        baum = A.baum_k(X, y, 4)
        Q = rng.integers(0, 5, size=(60, 6)).astype(float)
        assert [A.baum_wert(baum, x) for x in Q] == list(A.baum_vorhersagen(baum, Q))


def test_alle_merkmale_gleich_den_einzelnen_merkmalen():
    inst = D.baue_labyrinth(6, 22, 100001, 10)
    lab, T = inst.lab, inst.T
    for h in (C.LETZTE, C.ZAEHLER):
        H = A.n_hinweise(h, T)
        X = A.alle_merkmale(lab, h, H)
        assert X.shape[0] == lab.n_zustaende * H
        for s in range(lab.n_zustaende):
            for k in range(H):
                assert list(X[s * H + k]) == A.merkmale(lab, s, k, h)


def test_ohne_abhaengigkeit_vom_hinweis_ist_die_exakte_bewertung_die_der_gewoehnlichen():
    inst = D.baue_labyrinth(10, 22, 100005, 10)
    pi = lerne(inst.lab, [p for l in D.experten_laeufe(inst, 100005, 2) for p in l], "Tabelle", 0)
    for h in (C.LETZTE, C.ZAEHLER):
        breit = np.repeat(pi[:, None, :], A.n_hinweise(h, inst.T), axis=1)
        assert A.rueckgabe_hinweis(inst.lab, breit, inst.T, h) == pytest.approx(B.rueckgabe(inst.lab, pi, inst.T), abs=1e-9)
        d_alt = np.sum(B.verteilungen(inst.lab, pi, inst.T), axis=0)
        d_neu = np.sum([d if d.ndim == 1 else d.sum(axis=1) for d in A.verteilungen_hinweis(inst.lab, breit, inst.T, h)[0]], axis=0)
        assert np.allclose(d_alt, d_neu, atol=1e-9)


def test_spur_folgt_dem_hinweis_und_den_uebergaengen():
    inst = D.baue_labyrinth(10, 22, 100007, 10)
    for h in (C.LETZTE, C.ZAEHLER):
        trip = A.tripel(D.experten_laeufe(inst, 100007, 3), h)
        pi = A.lerne_hinweis(inst.lab, trip, "Tabelle", 0, h, True, inst.T)
        spur = A.lerner_spur(inst, pi, h, 100007)
        assert spur and spur[0][1] == inst.lab.start and len(spur) <= inst.T
        vorher = C.KEIN
        for t, s, hinweis, akt, s2 in spur:
            assert hinweis == (vorher if h == C.LETZTE else t) and inst.lab.P[s, akt, s2] > 0
            vorher = akt
        assert all(spur[i][4] == spur[i + 1][1] for i in range(len(spur) - 1))
        assert spur[-1][4] == inst.lab.ziel or len(spur) == inst.T


def test_experten_lauf_nutzt_die_zelle_und_die_labyrinthe_stammen_aus_dem_seed():
    lab_a = neues_labyrinth(6, 6, 100001, 0.22, 0.1)
    lab_b = neues_labyrinth(6, 6, 100001, 0.22, 0.1)
    assert lab_a.zellen == lab_b.zellen and np.array_equal(lab_a.P, lab_b.P)
    inst = D.baue_labyrinth(6, 22, 100001, 10)
    for l in D.experten_laeufe(inst, 100001, 4):
        assert all(a == int(inst.aktion[s]) for s, a in l)
