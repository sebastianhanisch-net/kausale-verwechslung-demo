"""Verdikte (reine Funktionen): jeder Zweig, mit synthetischen Ergebnissen, damit die Regel „schadet / hilft / kein klarer Effekt“, ihre Schwellen und die Aussagen genau getestet sind."""

import pytest

import kvv_algorithm as A
import kvv_constants as C
import kvv_evaluation as ev


def _r(regrets, do=None, emp=0.5, etiketten=60.0):
    do = do if do is not None else regrets
    return [{"regret": r, "regret_do": d, "emp": emp, "ausfall": r > 5.0, "etiketten": etiketten} for r, d in zip(regrets, do)]


def _paar(n_schlechter, n_besser, differenz_schlechter=2.0, differenz_besser=2.0, n=40):
    """K0 mit lauter Regret 10, K1 mit n_schlechter Labyrinthen um `differenz_schlechter` schlechter, n_besser um `differenz_besser` besser, der Rest gleich."""
    k0 = [10.0] * n
    k1 = [10.0 + differenz_schlechter] * n_schlechter + [10.0 - differenz_besser] * n_besser + [10.0] * (n - n_schlechter - n_besser)
    return _r(k0), _r(k1)


def test_die_regel_schadet_hilft_kein_effekt_an_den_schwellen():
    assert (C.SCHWELLE, C.MIN_LABYRINTHE) == (1.0, 30)
    assert ev.urteil(*_paar(40, 0))["art"] == "schadet"
    assert ev.urteil(*_paar(30, 0, 2.0))["art"] == "schadet"                       # genau 30 Labyrinthe, Mittel 1,5 über der Schwelle
    u = ev.urteil(*_paar(29, 0, 2.0))
    assert u["art"] == "kein" and u["nur"] == 29                                    # Mittel 1,45, aber nur 29 Labyrinthe
    assert ev.urteil(*_paar(0, 40))["art"] == "hilft" and ev.urteil(*_paar(0, 30, 2.0, 2.0))["art"] == "hilft"
    u = ev.urteil(*_paar(0, 29, 2.0, 2.0))
    assert u["art"] == "kein" and u["nur"] == 29
    assert ev.urteil(*_paar(40, 0, differenz_schlechter=1.0))["art"] == "kein"      # Mittel genau 1,0 zählt noch nicht (und 1,0 ist auch pro Labyrinth nicht „mehr als 1,0“)
    assert ev.urteil(*_paar(40, 0, differenz_schlechter=1.01))["art"] == "schadet"
    u = ev.urteil(*_paar(40, 0, differenz_schlechter=0.9))
    assert u["art"] == "kein" and u["nur"] is None and u["gleich"] == 40
    u = ev.urteil(*_paar(10, 10, 5.0, 5.0))
    assert u["art"] == "kein" and u["differenz"] == pytest.approx(0.0) and (u["schlechter"], u["besser"], u["gleich"]) == (10, 10, 20)
    # Ein Mittelwert über der Schwelle, getragen von einem einzigen Labyrinth
    k0, k1 = _r([10.0] * 40), _r([10.0] * 39 + [60.0])
    u = ev.urteil(k0, k1)
    assert u["art"] == "kein" and u["nur"] == 1 and u["differenz"] == pytest.approx(1.25)


def test_urteil_zaehlt_die_labyrinthe_mit_dem_unterschied_ueber_die_schwelle():
    assert A.vergleich(*_paar(7, 5, 3.0, 2.0)) == (7, 5, 28)
    assert A.vergleich(*_paar(0, 0)) == (0, 0, 40)


def _settings(**kw):
    return ev.Settings(**{"lerner": 0, "hinweis": C.LETZTE, "rutschen": 10, "n": 3, **kw})


def test_verdict_experiment_schadet_mit_zahlen_im_text():
    k0, k1 = _paar(40, 0, 3.0)
    art, text = ev.verdict_experiment(_settings(), k0, k1, _r([40.0] * 40))
    assert art == "warning" and "**Schadet**" in text and "10,00 ohne Hinweis, 13,00 mit dem Hinweis aus den Demos, 40,00 mit zufälligem Hinweis" in text
    assert "in 40 Labyrinthen um mehr als 1,0 größer, in 0 kleiner, in 0 innerhalb der Schwelle" in text and "Tabelle, Hinweis „letzte Aktion“, Rutschen 10 %, 3 Läufe des Experten, 40 Labyrinthe" in text
    assert "ist der Regret 13,00 bei einer Empfindlichkeit von 0,50" in text


def test_verdict_experiment_hilft_und_kein_effekt_und_nur_n():
    k0, k1 = _paar(0, 40, 2.0, 3.0)
    art, text = ev.verdict_experiment(_settings(n=1), k0, k1, k1)
    assert art == "success" and "**Hilft**" in text and "1 Lauf des Experten" in text and "3 Läufe" not in text
    k0, k1 = _paar(3, 3, 0.4, 0.4)
    art, text = ev.verdict_experiment(_settings(), k0, k1, k1)
    assert art == "info" and "**Kein klarer Effekt**" in text and "tragen den Unterschied" not in text
    k0, k1 = _r([10.0] * 40), _r([10.0] * 39 + [60.0])
    art, text = ev.verdict_experiment(_settings(), k0, k1, k1)
    assert art == "info" and "nur 1 Labyrinthe tragen den Unterschied" in text and "schadet hier nur in diesen Labyrinthen, nicht in den mindestens 30 von 40, die die Regel verlangt" in text
    k0, k1 = _r([10.0] * 40), _r([10.0] * 39 + [-40.0])
    assert "hilft hier nur in diesen Labyrinthen, nicht in den mindestens 30 von 40, die die Regel verlangt" in ev.verdict_experiment(_settings(), k0, k1, k1)[1]


def test_verdict_experiment_eingriffstest_nur_wenn_er_ueber_die_schwelle_geht():
    k0 = _r([0.0] * 40)
    unsichtbar = _r([0.0] * 40, do=[67.54] * 40, emp=0.9)
    art, text = ev.verdict_experiment(_settings(rutschen=0), k0, unsichtbar, unsichtbar)
    assert art == "info" and "**Kein klarer Effekt**" in text and "ist der Regret 67,54 bei einer Empfindlichkeit von 0,90" in text
    assert "zeigt es in dieser Einstellung nicht" in text and "Rutschen 0 %" in text
    gleich = _r([0.0] * 40, do=[0.5] * 40)
    text = ev.verdict_experiment(_settings(), k0, gleich, gleich)[1]
    assert "zeigt es in dieser Einstellung nicht" not in text and "ist der Regret 0,50 bei" in text


def test_verdict_experiment_ohne_hinweis():
    k0 = _r([4.0] * 40)
    art, text = ev.verdict_experiment(_settings(hinweis=C.OHNE), k0, k0, k0)
    assert art == "info" and "nichts zu vergleichen" in text and "4,00" in text and "3 Läufe des Experten" in text


def test_verdict_einzeln_zweige():
    s = _settings()
    r0 = {"regret": 6.68, "regret_do": 6.68, "emp": 0.0, "ausfall": True}
    r1 = {"regret": 17.32, "regret_do": 66.18, "emp": 0.864, "ausfall": True}
    art, text = ev.verdict_einzeln(s, r0, r1)
    assert art == "warning" and "um 10,64 größer" in text and "Regret 66,18 statt 17,32" in text and "86,4 %" in text and "keine Messung" in text
    art, text = ev.verdict_einzeln(s, r1, r0)
    assert art == "success" and "um 10,64 kleiner" in text and "Eingriffstest" not in text
    art, text = ev.verdict_einzeln(s, r0, {**r0, "regret": 7.5})
    assert art == "info" and "innerhalb der Schwelle von 1,0" in text
    art, text = ev.verdict_einzeln(s, {**r0, "regret": 0.0}, {**r0, "regret": 0.0, "regret_do": 67.54, "emp": 0.945})
    assert art == "info" and "Regret 67,54 statt 0,00" in text
    art, text = ev.verdict_einzeln(_settings(hinweis=C.OHNE), r0, r0)
    assert art == "info" and "Ohne Hinweis" in text and "6,68" in text
    assert "1 Lauf des Experten" in ev.verdict_einzeln(_settings(n=1), r0, r1)[1]


def _f(training, frisch):
    return [{"training": training, "frisch": frisch, "regret": 1.0}] * 4


def test_verdict_treffer_alle_zweige():
    s = _settings()
    art, text = ev.verdict_treffer(s, _f(1.0, 0.9281), _f(1.0, 0.6502))
    assert art == "warning" and "Trainingsdaten 1,0000 ohne gegen 1,0000 mit Hinweis, frische Demonstrationen 0,9281 ohne gegen 0,6502 mit Hinweis" in text and "erst an Daten" in text
    art, text = ev.verdict_treffer(s, _f(1.0, 0.9281), _f(1.0, 0.8904))
    assert art == "info" and "gilt kein Unterschied" in text
    art, text = ev.verdict_treffer(s, _f(0.9, 0.80), _f(0.9, 0.9))
    assert art == "success" and "höher" in text
    art, text = ev.verdict_treffer(s, _f(1.0, 0.9), _f(0.8, 0.5))                       # auch im Training unterschiedlich: nicht der Fall „erst auf frischen Demonstrationen“
    assert art == "warning" and "erst an Daten" not in text and "schon auf den Trainingsdaten" in text
    assert "dieselben Beispiele" not in text
    assert "dieselben Beispiele" in ev.verdict_treffer(_settings(rutschen=0), _f(1.0, 1.0), _f(1.0, 1.0))[1]
    art, text = ev.verdict_treffer(s, _f(1.0, 0.9), _f(1.0, 0.94))                      # Unterschied 0,04: unter der Schwelle
    assert art == "info" and "gilt kein Unterschied" in text
    art, text = ev.verdict_treffer(s, _f(1.0, 0.9), _f(1.0, 0.8))                       # Unterschied 0,1: darüber
    assert art == "warning"


def _z(regrets, referenz):
    namen = ("Hinweis weglassen (K0)", "A", "B", "C")
    return [{"name": n, "regret": r, "referenz": ref, "abstand": r - ref} for n, r, ref in zip(namen, regrets, referenz)]


def test_verdict_abhilfen_alle_zweige():
    art, text = ev.verdict_abhilfen(_z([5, 5.5, 5.9, 6.0], [5, 5, 5, 5]))
    assert art == "success" and "Alle gezeigten Abhilfen" in text and "A, B, C" in text and "Hinweis weglassen" not in text
    art, text = ev.verdict_abhilfen(_z([5, 7, 9, 12], [5, 5, 5, 5]))
    assert art == "warning" and "Keine der gezeigten Abhilfen" in text
    art, text = ev.verdict_abhilfen(_z([5, 6.0, 6.01, 12], [5, 5, 5, 5]))
    assert art == "info" and "liegen: A. Darüber liegen: B, C." in text


def test_abhilfen_zeilen_rechnen_abstand_zum_eigenen_vergleich():
    r0, r1 = _r([2.0] * 4), _r([6.0] * 4, etiketten=60.0)
    kurve = {n: (_r([1.0] * 4), _r([3.0] * 4, etiketten=500.0), _r([9.0] * 4)) for n in C.NS}
    dag = lambda regret: [[(k, {"regret": regret, "ausfall": regret > 5}, 100 * (k + 1)) for k in range(11)] for _ in range(4)]     # noqa: E731
    zeilen = ev.abhilfen_zeilen(3, r0, r1, kurve, dag(4.0), dag(7.0), _r([4.0] * 4, etiketten=120.0), _r([2.0] * 4, etiketten=150.0))
    assert [z["name"] for z in zeilen] == ["Hinweis weglassen (K0)", "Verhaltensklonen mit Hinweis (K1)", "Mehr Läufe (N = 55)", "DAgger, 10 Runden", "Eingriff iv1", "Eingriff iv4"]
    assert [z["regret"] for z in zeilen] == [2.0, 6.0, 3.0, 7.0, 4.0, 2.0] and [z["referenz"] for z in zeilen] == [2.0, 2.0, 1.0, 4.0, 2.0, 2.0]
    assert [z["abstand"] for z in zeilen] == [0.0, 4.0, 2.0, 3.0, 2.0, 0.0] and [z["etiketten"] for z in zeilen][2:] == [500.0, 1100.0, 120.0, 150.0]
    assert [z["ausfall"] for z in zeilen] == [0, 4, 0, 4, 0, 0]


def test_zahlen_im_deutschen_format():
    assert ev.zahl(3.14159) == "3,14" and ev.zahl(0.0) == "0,00" and ev.zahl(1.0, 1) == "1,0" and ev.prozent(0.056) == "5,6 %"
    assert ev.laeufe_text(1) == "1 Lauf des Experten" and ev.laeufe_text(3) == "3 Läufe des Experten" and ev.laeufe_dativ(3) == "3 Läufen des Experten"
    assert ev.reihe_text({1: 11.16, 3: 5.08, 8: 3.0}) == "11,16 → 5,08 → 3,00"
    assert ev.hinweis_text(C.KEIN, C.LETZTE) == "keine" and ev.hinweis_text(1, C.LETZTE) == "→ Osten" and ev.hinweis_text(7, C.ZAEHLER) == "7"
