"""Die Zahlen der README und der App-Texte, nachgerechnet über dieselben Funktionen wie die App (DEMO-PLAYBOOK §5, Schicht Zahlen).

Messbasis, wenn nichts anderes steht: 40 feste Labyrinthe (10 × 10, 22 % Regale, Zufalls-Seeds 100000 bis 100039), Rutschen 10 %, Mittel des Regrets über die Labyrinthe.
K0 ohne Hinweis, K1 Hinweis wie in den Demos, K2 zufälliger Hinweis (Platzhalter). Die Zahlen sind in dieser Demo neu gemessen (nicht aus dem Plan übernommen);
die Messung ist deterministisch (SplitMix64), die Werte stehen daher auf die angegebene Stelle genau."""

import functools
import pathlib

import numpy as np
import pytest

import kvv_algorithm as A
import kvv_constants as C
import kvv_evaluation as ev

NAMEN = ("Tabelle", "1-NN", "Baum3", "Baum5", "Baum8")
Z = ev.zahl
L, U = C.LETZTE, C.ZAEHLER


@functools.lru_cache(maxsize=None)
def welt(p):
    return A.feste_welt(10, 22, p)


@functools.lru_cache(maxsize=None)
def mess(p, lerner, hinweis, n, kond, w=1.0, extra=None):
    art, tiefe = C.LERNER_ARTEN[lerner]
    return A.messe(welt(p), art, tiefe, hinweis, n, kond, w, extra)


def reihe(p, lerner, hinweis, kond, ns=C.NS, schluessel="regret"):
    return [Z(A.mittel(mess(p, lerner, hinweis, n, kond), schluessel)) for n in ns]


def zeile(p, lerner, hinweis, n):
    """K0 -> K1 [schlechter/besser/gleich] Art."""
    r0, r1 = mess(p, lerner, hinweis, n, "K0"), mess(p, lerner, hinweis, n, "K1")
    s, b, g = A.vergleich(r0, r1)
    return f"{Z(A.mittel(r0))}->{Z(A.mittel(r1))} [{s}/{b}/{g}] {ev.urteil(r0, r1)['art']}"


def test_messbasis():
    assert len(welt(10)) == 40 and [w[0] for w in welt(10)] == list(range(100000, 100040)) and (C.SCHWELLE, C.MIN_LABYRINTHE) == (1.0, 30)
    assert all(w[1].lab.zeilen == 10 and w[1].lab.spalten == 10 for w in welt(10)) and C.NS == (1, 3, 8, 21, 55) and C.RUNDEN == (0, 1, 2, 5, 10)


# --- Tabelle -------------------------------------------------------------------------------------------------------------------------------

def test_tabelle_letzte_aktion_schadet_bei_jedem_n_bis_21_und_bei_55_nicht_mehr_klar():
    assert reihe(10, 0, L, "K0") == ["11,16", "5,08", "3,00", "1,22", "0,35"]
    assert reihe(10, 0, L, "K1") == ["26,74", "13,91", "8,26", "3,28", "0,83"]
    assert [zeile(10, 0, L, n).split(" ", 1)[1] for n in C.NS] == ["[40/0/0] schadet", "[40/0/0] schadet", "[40/0/0] schadet", "[36/0/4] schadet", "[0/0/40] kein"]
    assert zeile(10, 0, L, 3) == "5,08->13,91 [40/0/0] schadet"


def test_tabelle_schrittzaehler_schadet_bei_jedem_n():
    assert reihe(10, 0, U, "K0") == ["11,16", "5,08", "3,00", "1,22", "0,35"]
    assert reihe(10, 0, U, "K1") == ["61,16", "50,54", "35,34", "21,10", "10,42"]
    assert all(zeile(10, 0, U, n).endswith("[40/0/0] schadet") for n in C.NS)


def test_ausfaelle_der_tabelle_bei_3_laeufen():
    for h, k1 in ((L, 40), (U, 40)):
        assert sum(x["ausfall"] for x in mess(10, 0, h, 3, "K0")) == 16 and sum(x["ausfall"] for x in mess(10, 0, h, 3, "K1")) == k1
    assert (sum(x["ausfall"] for x in mess(10, 0, L, 8, "K0")), sum(x["ausfall"] for x in mess(10, 0, L, 8, "K1"))) == (3, 35)
    assert (sum(x["ausfall"] for x in mess(10, 0, L, 1, "K0")), sum(x["ausfall"] for x in mess(10, 0, L, 1, "K1"))) == (38, 40)


def test_k2_zufaelliger_hinweis_ist_bei_der_tabelle_noch_schlimmer_als_k1():
    assert reihe(10, 0, L, "K2") == ["66,34", "46,06", "14,07", "4,27", "1,96"]
    assert reihe(10, 0, U, "K2") == ["69,39", "69,31", "68,93", "66,15", "46,55"]


def test_eingriffstest_und_empfindlichkeit_der_tabelle():
    assert reihe(10, 0, L, "K1", schluessel="regret_do") == ["66,30", "63,45", "58,26", "49,53", "41,65"]
    assert [Z(A.mittel(mess(10, 0, L, n, "K1"), "emp"), 3) for n in C.NS] == ["0,822", "0,882", "0,929", "0,967", "0,996"]
    assert [Z(A.mittel(mess(10, 0, U, n, "K1"), "emp"), 3) for n in C.NS] == ["0,871", "0,926", "0,958", "0,983", "0,996"]
    assert reihe(10, 0, U, "K1", schluessel="regret_do") == ["69,39", "69,35", "69,26", "69,13", "68,93"]


def test_ohne_rutschen_bleibt_der_schaden_der_tabelle_unsichtbar_aber_der_eingriffstest_zeigt_ihn():
    for h in (L, U):
        for n in C.NS:
            assert all(abs(x["regret"]) < 1e-9 for x in mess(0, 0, h, n, "K0") + mess(0, 0, h, n, "K1"))
    assert reihe(0, 0, L, "K1", schluessel="regret_do") == ["67,54"] * 5 and reihe(0, 0, U, "K1", schluessel="regret_do") == ["71,57"] * 5
    assert [Z(A.mittel(mess(0, 0, L, n, "K1"), "emp"), 3) for n in C.NS] == ["0,945"] * 5 and [Z(A.mittel(mess(0, 0, U, n, "K1"), "emp"), 3) for n in C.NS] == ["1,000"] * 5
    assert reihe(0, 0, L, "K2") == ["68,40", "43,39", "10,12", "0,00", "0,00"] and reihe(0, 0, U, "K2") == ["71,57", "71,48", "71,07", "67,71", "43,99"]
    assert [Z(A.mittel(mess(0, 0, L, n, "K1"), "etiketten"), 1) for n in C.NS] == ["18,2", "54,6", "145,6", "382,2", "1001,0"]


# --- 1-NN und Bäume --------------------------------------------------------------------------------------------------------------------------

def test_1nn_letzte_aktion_kein_klarer_effekt_schrittzaehler_schadet():
    assert [zeile(10, 1, L, n) for n in C.NS] == ["12,69->11,44 [10/20/10] kein", "5,59->5,30 [9/15/16] kein", "3,03->3,28 [7/6/27] kein", "1,15->1,37 [5/3/32] kein", "0,34->0,43 [1/0/39] kein"]
    assert [zeile(10, 1, U, n) for n in C.NS] == ["12,69->43,35 [38/2/0] schadet", "5,59->26,45 [39/0/1] schadet", "3,03->13,02 [38/0/2] schadet", "1,15->6,15 [38/0/2] schadet", "0,34->2,66 [35/0/5] schadet"]


def test_1nn_empfindlichkeit_und_eingriffstest():
    assert [Z(A.mittel(mess(10, 1, L, n, "K1"), "emp"), 3) for n in C.NS] == ["0,119", "0,127", "0,102", "0,080", "0,048"]
    assert [Z(A.mittel(mess(10, 1, U, n, "K1"), "emp"), 3) for n in C.NS] == ["0,910", "0,888", "0,862", "0,879", "0,883"]
    assert reihe(10, 1, L, "K2") == ["30,28", "20,86", "8,32", "2,51", "1,30"] and reihe(10, 1, U, "K2") == ["53,74", "43,63", "33,33", "18,94", "8,61"]


def test_baeume_kein_klarer_effekt_bei_3_laeufen():
    assert zeile(10, 2, L, 3) == "45,99->47,03 [3/3/34] kein" and zeile(10, 3, L, 3) == "17,17->14,55 [5/7/28] kein" and zeile(10, 4, L, 3) == "3,22->3,10 [6/3/31] kein"
    assert zeile(10, 2, U, 3) == "45,99->46,26 [5/2/33] kein" and zeile(10, 3, U, 3) == "17,17->17,86 [7/2/31] kein" and zeile(10, 4, U, 3) == "3,22->3,88 [8/0/32] kein"


def test_baeume_ueber_alle_n_nie_schadet_und_nie_hilft():
    for lerner in (2, 3, 4):
        for h in (L, U):
            assert all(ev.urteil(mess(10, lerner, h, n, "K0"), mess(10, lerner, h, n, "K1"))["art"] == "kein" for n in C.NS), (lerner, h)


def test_baum_5_mit_letzter_aktion_im_mittel_besser_aber_nicht_klar():
    assert reihe(10, 3, L, "K0") == ["16,63", "17,17", "15,17", "15,83", "15,80"] and reihe(10, 3, L, "K1") == ["14,95", "14,55", "10,66", "10,39", "13,06"]
    assert [A.vergleich(mess(10, 3, L, n, "K0"), mess(10, 3, L, n, "K1")) for n in C.NS] == [(3, 4, 33), (5, 7, 28), (6, 6, 28), (1, 10, 29), (4, 6, 30)]
    assert (sum(x["ausfall"] for x in mess(10, 3, L, 3, "K0")), sum(x["ausfall"] for x in mess(10, 3, L, 3, "K1"))) == (27, 22)


def test_baeume_empfindlichkeit_bleibt_klein():
    emp = [A.mittel(mess(10, lerner, h, n, "K1"), "emp") for lerner in (2, 3, 4) for h in (L, U) for n in C.NS]
    assert (Z(min(emp)), Z(max(emp))) == ("0,02", "0,19")
    assert [Z(A.mittel(mess(10, 3, L, n, "K1"), "emp"), 3) for n in C.NS] == ["0,070", "0,097", "0,106", "0,081", "0,064"]


def test_ohne_rutschen_bei_1nn_und_schrittzaehler_baeumen_kein_unterschied_im_einsatz():
    for n in C.NS:
        for h in (L, U):
            for lerner in (0, 1, 4):                                        # Tabelle, 1-NN, Baum Tiefe 8: Regret 0 in jedem Labyrinth, mit und ohne Hinweis
                assert all(abs(x["regret"]) < 1e-9 for x in mess(0, lerner, h, n, "K0") + mess(0, lerner, h, n, "K1")), (lerner, h, n)
        for lerner in (2, 3):                                               # Bäume Tiefe 3 und 5 mit dem Schrittzähler: in jedem Labyrinth derselbe Regret wie ohne Hinweis
            assert [x["regret"] for x in mess(0, lerner, U, n, "K0")] == pytest.approx([x["regret"] for x in mess(0, lerner, U, n, "K1")], abs=1e-9), (lerner, n)


def test_ohne_rutschen_baum_5_mit_letzter_aktion_hilft_in_6_labyrinthen_nicht_klar():
    assert zeile(0, 3, L, 3) == "23,25->12,50 [0/6/34] kein" and zeile(0, 2, L, 3) == "55,60->52,02 [0/2/38] kein"
    assert all(ev.urteil(mess(0, 3, L, n, "K0"), mess(0, 3, L, n, "K1"))["nur"] == 6 for n in C.NS)
    assert (sum(x["ausfall"] for x in mess(0, 3, L, 3, "K0")), sum(x["ausfall"] for x in mess(0, 3, L, 3, "K1"))) == (13, 7)


def test_empfindlichkeit_und_eingriffstest_ohne_rutschen():
    assert [Z(A.mittel(mess(0, i, L, 3, "K1"), "emp"), 3) for i in range(5)] == ["0,945", "0,087", "0,039", "0,065", "0,074"]
    assert [Z(A.mittel(mess(0, i, L, 3, "K1"), "regret_do")) for i in range(5)] == ["67,54", "8,44", "53,30", "13,70", "1,86"]
    assert [Z(A.mittel(mess(0, i, U, 3, "K1"), "regret_do")) for i in range(5)] == ["71,57", "69,93", "55,60", "25,00", "4,59"]


# --- weitere Rutschwerte ---------------------------------------------------------------------------------------------------------------------

def test_rutschen_5_und_20_prozent_bei_3_laeufen():
    assert [zeile(5, i, L, 3) for i in range(5)] == ["2,93->8,42 [40/0/0] schadet", "5,41->4,37 [8/17/15] kein", "55,79->52,84 [2/7/31] kein", "25,05->16,43 [3/10/27] kein", "2,75->2,45 [6/1/33] kein"]
    assert [zeile(5, i, U, 3) for i in range(5)] == ["2,93->32,77 [40/0/0] schadet", "5,41->20,40 [37/2/1] schadet", "55,79->55,33 [0/2/38] kein", "25,05->23,48 [0/1/39] kein", "2,75->2,80 [1/0/39] kein"]
    assert [zeile(20, i, L, 3) for i in range(5)] == ["7,85->20,17 [40/0/0] schadet", "5,84->6,28 [11/13/16] kein", "30,58->30,15 [2/3/35] kein", "8,40->8,15 [3/5/32] kein", "3,06->4,17 [8/0/32] kein"]
    assert [zeile(20, i, U, 3) for i in range(5)] == ["7,85->61,04 [40/0/0] schadet", "5,84->29,46 [39/0/1] schadet", "30,58->32,24 [5/2/33] kein", "8,40->8,31 [2/3/35] kein", "3,06->3,65 [4/0/36] kein"]


# --- Gewicht im 1-NN -------------------------------------------------------------------------------------------------------------------------

def test_1nn_gewicht_des_hinweises():
    k1 = lambda h, gi: mess(10, 1, h, 3, "K1", C.GEWICHTE[gi])                                              # noqa: E731
    assert [Z(A.mittel(k1(L, gi))) for gi in range(5)] == ["3,67", "3,67", "5,30", "6,94", "6,97"] and [Z(A.mittel(k1(U, gi))) for gi in range(5)] == ["4,69", "7,98", "26,45", "28,81", "28,81"]
    assert [Z(A.mittel(k1(L, gi), "emp"), 3) for gi in range(5)] == ["0,012", "0,012", "0,127", "0,329", "0,423"] and [Z(A.mittel(k1(U, gi), "emp"), 3) for gi in range(5)] == ["0,015", "0,147", "0,888", "1,000", "1,000"]
    r0 = mess(10, 1, L, 3, "K0")
    assert [A.vergleich(r0, k1(L, gi)) for gi in range(5)] == [(0, 20, 20), (0, 20, 20), (9, 15, 16), (20, 8, 12), (20, 8, 12)]
    assert [ev.urteil(r0, k1(L, gi))["art"] for gi in range(5)] == ["kein"] * 5 and [ev.urteil(r0, k1(U, gi))["art"] for gi in range(5)] == ["kein", "kein", "schadet", "schadet", "schadet"]


# --- Eingriffe -------------------------------------------------------------------------------------------------------------------------------

def test_eingriffe_bei_3_laeufen_tabelle_und_1nn():
    def e(i, h, ex):
        return mess(10, i, h, 3, "K1", 1.0, ex)
    assert [Z(A.mittel(e(0, L, x))) for x in ("iv1", "iv4")] == ["7,39", "5,08"] and [Z(A.mittel(e(0, L, x), "etiketten"), 1) for x in ("iv1", "iv4")] == ["120,2", "150,8"]
    assert [Z(A.mittel(e(0, U, x))) for x in ("iv1", "iv4")] == ["49,90", "5,08"] and [Z(A.mittel(e(0, U, x), "etiketten"), 1) for x in ("iv1", "iv4")] == ["120,2", "1874,1"]
    assert Z(A.mittel(mess(10, 0, L, 3, "K0"), "etiketten"), 1) == "60,1" and [Z(A.mittel(e(1, h, x), "etiketten"), 1) for h, x in ((L, "iv4"), (U, "iv4"))] == ["150,8", "1874,1"]
    assert [Z(A.mittel(e(1, L, x))) for x in ("iv1", "iv4")] == ["5,70", "5,59"] and [Z(A.mittel(e(1, U, x))) for x in ("iv1", "iv4")] == ["17,68", "5,59"]
    assert [Z(A.mittel(e(2, L, x))) for x in ("iv1", "iv4")] == ["45,89", "45,19"] and [Z(A.mittel(e(3, L, x))) for x in ("iv1", "iv4")] == ["15,01", "15,84"] and [Z(A.mittel(e(4, L, x))) for x in ("iv1", "iv4")] == ["2,67", "2,34"]
    assert [Z(A.mittel(e(3, U, x))) for x in ("iv1", "iv4")] == ["17,90", "17,22"]


def test_iv4_gleicht_bei_tabelle_und_1nn_k0_in_jedem_labyrinth():
    for i in (0, 1):
        for h in (L, U):
            r0, iv4 = mess(10, i, h, 3, "K0"), mess(10, i, h, 3, "K1", 1.0, "iv4")
            assert [x["regret"] for x in r0] == pytest.approx([x["regret"] for x in iv4], abs=1e-9)


# --- Trefferquote ----------------------------------------------------------------------------------------------------------------------------

def test_trefferquote_bei_3_laeufen():
    def t(i, h):
        art, tiefe = C.LERNER_ARTEN[i]
        f0, f1 = A.messe_frisch(welt(10), art, tiefe, h, 3, "K0"), A.messe_frisch(welt(10), art, tiefe, h, 3, "K1")
        return [Z(A.mittel(f, k), 4) for k in ("training", "frisch") for f in (f0, f1)], ev.verdict_treffer(ev.Settings(rutschen=10, n=3, lerner=i, hinweis=h), f0, f1)[0]
    assert t(0, L) == (["1,0000", "1,0000", "0,9281", "0,8904"], "info") and t(0, U) == (["1,0000", "1,0000", "0,9281", "0,6502"], "warning")
    assert t(1, L) == (["1,0000", "1,0000", "0,9628", "0,9577"], "info") and t(1, U) == (["1,0000", "1,0000", "0,9628", "0,8326"], "warning")
    assert t(3, L) == (["0,9504", "0,9580", "0,9164", "0,9206"], "info") and t(3, U) == (["0,9504", "0,9512", "0,9164", "0,9100"], "info")
    assert t(2, L)[1] == t(2, U)[1] == t(4, L)[1] == t(4, U)[1] == "info"
    for i in (2, 3, 4):
        for h in (L, U):
            ws = t(i, h)[0]                                                  # [Training K0, Training K1, frisch K0, frisch K1]
            assert abs(float(ws[0].replace(",", ".")) - float(ws[1].replace(",", "."))) < 0.01 and abs(float(ws[2].replace(",", ".")) - float(ws[3].replace(",", "."))) < 0.01, (i, h, ws)
    f0, f1 = A.messe_frisch(welt(10), "Tabelle", 0, L, 3, "K0"), A.messe_frisch(welt(10), "Tabelle", 0, L, 3, "K1")
    assert Z(A.mittel(f0, "frisch") - A.mittel(f1, "frisch"), 4) == "0,0377" and A.mittel(f0, "frisch") - A.mittel(f1, "frisch") <= C.TREFFER_SCHWELLE


# --- DAgger und mehr Läufe -------------------------------------------------------------------------------------------------------------------

@functools.lru_cache(maxsize=None)
def dag(i, h, mit):
    art, tiefe = C.LERNER_ARTEN[i]
    return A.messe_dagger(welt(10), art, tiefe, h, mit)


def dag_reihe(i, h, mit):
    return [Z(A.mittel([{"r": x[k][1]["regret"]} for x in dag(i, h, mit)], "r")) for k in C.RUNDEN]


def dag_etiketten(i, h, mit):
    return Z(float(np.mean([x[10][2] for x in dag(i, h, mit)])), 1)


def test_dagger_tabelle():
    assert dag_reihe(0, L, False) == ["11,16", "7,55", "5,63", "4,58", "2,99"] and dag_etiketten(0, L, False) == "282,8"
    assert dag_reihe(0, L, True) == ["26,74", "19,55", "14,34", "8,68", "5,91"] and dag_etiketten(0, L, True) == "335,1"
    assert dag_reihe(0, U, True) == ["61,16", "60,58", "59,21", "54,44", "44,09"] and dag_etiketten(0, U, True) == "703,0"


def test_dagger_1nn_und_baum5():
    assert dag_reihe(1, L, False) == ["12,69", "6,45", "4,93", "3,81", "2,66"] and dag_reihe(1, L, True) == ["11,44", "5,72", "4,98", "3,77", "2,52"]
    assert dag_reihe(1, U, True) == ["43,35", "34,41", "31,90", "18,87", "7,89"] and (dag_etiketten(1, L, False), dag_etiketten(1, L, True), dag_etiketten(1, U, True)) == ("278,5", "273,9", "425,6")
    assert dag_reihe(3, L, False) == ["16,63", "12,17", "11,70", "11,28", "12,67"] and dag_reihe(3, L, True) == ["14,95", "11,95", "12,74", "13,17", "7,14"]
    assert dag_reihe(3, U, True) == ["16,88", "15,13", "17,07", "10,24", "11,65"]


def test_mehr_laeufe_reichen_nicht_beim_schrittzaehler():
    """N = 55 (im Mittel 1118,7 Etiketten) gegen K0 mit 55 Läufen."""
    assert (Z(A.mittel(mess(10, 0, L, 55, "K1"))), Z(A.mittel(mess(10, 0, U, 55, "K1"))), Z(A.mittel(mess(10, 0, L, 55, "K0")))) == ("0,83", "10,42", "0,35")
    assert Z(A.mittel(mess(10, 0, U, 55, "K1"), "etiketten"), 1) == "1118,7"


def test_abhilfen_zeilen_der_standardeinstellung_und_ihr_verdikt():
    s = ev.Settings()
    r0, r1 = mess(10, 0, L, 3, "K0"), mess(10, 0, L, 3, "K1")
    kurve = {n: tuple(mess(10, 0, L, n, k) for k in ("K0", "K1", "K2")) for n in C.NS}
    z = ev.abhilfen_zeilen(s.n, r0, r1, kurve, dag(0, L, False), dag(0, L, True), mess(10, 0, L, 3, "K1", 1.0, "iv1"), mess(10, 0, L, 3, "K1", 1.0, "iv4"))
    assert [(x["name"], Z(x["regret"]), Z(x["abstand"])) for x in z] == [("Hinweis weglassen (K0)", "5,08", "0,00"), ("Verhaltensklonen mit Hinweis (K1)", "13,91", "8,83"), ("Mehr Läufe (N = 55)", "0,83", "0,48"),
                                                                    ("DAgger, 10 Runden", "5,91", "2,93"), ("Eingriff iv1", "7,39", "2,32"), ("Eingriff iv4", "5,08", "0,00")]
    art, text = ev.verdict_abhilfen(z)
    assert art == "info" and text.startswith("Höchstens 1,0 über ihrem Vergleich ohne Hinweis liegen: Mehr Läufe (N = 55), Eingriff iv4. Darüber liegen: ")


# --- Presets und Standardfall (Zufalls-Seed 55) -----------------------------------------------------------------------------------------------

def test_presets_seed_55():
    erwartet = {"Standardfall: Tabelle, letzte Aktion, mit Rutschen": ("6,68", "17,32", "66,18", "0,864", 63),
                "Schaden unsichtbar: ohne Rutschen": ("0,00", "0,00", "68,71", "0,944", 54),
                "Schrittzähler: klarer Schaden": ("6,68", "53,82", "69,64", "0,919", 63),
                "Bäume: kein klarer Effekt": ("20,46", "20,46", "20,46", "0,000", 170),
                "1-NN: Gewicht des Hinweises": ("5,22", "15,80", "62,81", "1,000", 63)}
    assert set(erwartet) == set(C.PRESETS)
    for name, p in C.PRESETS.items():
        a = ev.analysiere(ev.Settings(p["groesse"], p["regal"], p["seed"], p["rutschen"], p["n"], p["lerner"], p["hinweis"], p["gewicht"]))
        assert (Z(a.r0["regret"]), Z(a.r1["regret"]), Z(a.r1["regret_do"]), Z(a.r1["emp"], 3), a.etiketten) == erwartet[name], name


# --- Nachträge nach der unabhängigen Aussagenprüfung (Texte eingeschränkt, neue Zahlen hier abgesichert) -----------------------------------------

def test_flache_baeume_weichen_auch_ohne_rutschen_vom_weg_des_experten_ab():
    """Ohne Rutschen und ohne Hinweis (K0): Baum Tiefe 3 und 5 haben Regret 55,60 bzw. 23,25 (alle N), Baum Tiefe 8, Tabelle und 1-NN 0,00."""
    for n in C.NS:
        assert [Z(A.mittel(mess(0, i, h, n, "K0"))) for i in (2, 3, 4) for h in (L, U)] == ["55,60", "55,60", "23,25", "23,25", "0,00", "0,00"], n
        assert all(abs(x["regret"]) < 1e-9 for i in (0, 1) for h in (L, U) for x in mess(0, i, h, n, "K0")), n
    app = (pathlib.Path(__file__).resolve().parent.parent / "app.py").read_text(encoding="utf-8")
    readme = (pathlib.Path(__file__).resolve().parent.parent / "README.md").read_text(encoding="utf-8")
    assert "Regret 55,60 bzw. 23,25 ohne Hinweis" in app and "Regret 55,60 bzw. 23,25 ohne Hinweis" in readme and "passt immer" not in app


def test_k2_beim_1nn_mit_letzter_aktion_ist_nach_der_regel_kein_klarer_effekt():
    r0, r1, r2 = (mess(10, 1, L, 1, k) for k in ("K0", "K1", "K2"))
    assert (Z(A.mittel(r0)), Z(A.mittel(r1)), Z(A.mittel(r2))) == ("12,69", "11,44", "30,28")
    assert A.vergleich(r0, r2) == (29, 6, 5) and ev.urteil(r0, r2)["art"] == "kein" and ev.urteil(r0, r2)["nur"] == 29
    assert ev.urteil(r0, r1)["art"] == "kein"
    r0, r2 = mess(10, 1, L, 3, "K0"), mess(10, 1, L, 3, "K2")
    assert A.vergleich(r0, r2) == (29, 6, 5) and ev.urteil(r0, r2)["art"] == "kein"
    r0, r1, r2 = (mess(10, 0, L, 3, k) for k in ("K0", "K1", "K2"))                   # Tabelle: der echte Hinweis schadet, K2 noch mehr
    assert (Z(A.mittel(r0)), Z(A.mittel(r1)), Z(A.mittel(r2))) == ("5,08", "13,91", "46,06") and ev.urteil(r0, r1)["art"] == "schadet"


def test_trefferquote_zeigt_den_schaden_bei_der_letzten_aktion_nur_schwach():
    f0, f1, f2 = (A.messe_frisch(welt(10), "Tabelle", 0, h, 3, k) for h, k in ((L, "K0"), (L, "K1"), (U, "K1")))
    d1, d2 = A.mittel(f0, "frisch") - A.mittel(f1, "frisch"), A.mittel(f0, "frisch") - A.mittel(f2, "frisch")
    assert (Z(-d1, 4), Z(-d2, 4)) == ("-0,0377", "-0,2779") and 0 < d1 <= C.TREFFER_SCHWELLE < d2 and C.TREFFER_SCHWELLE == 0.05
    s = ev.Settings(rutschen=10, n=3, lerner=0, hinweis=L)
    assert "gilt kein Unterschied" in ev.verdict_treffer(s, f0, f1)[1]
    assert Z(A.mittel(mess(10, 0, L, 3, "K1")) - A.mittel(mess(10, 0, L, 3, "K0"))) == "8,83"          # der Regret steigt in derselben Richtung


def test_dagger_beim_schrittzaehler_senkt_den_regret_nur_von_61_16_auf_44_09():
    mit, ohne = dag_reihe(0, U, True), dag_reihe(0, L, False)
    assert (mit[0], mit[-1], ohne[-1]) == ("61,16", "44,09", "2,99")
