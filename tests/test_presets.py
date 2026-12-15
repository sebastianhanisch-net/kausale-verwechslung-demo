"""Presets: Vollständigkeit, gültige Werte, Standard-Preset = Standardeinstellungen, jedes Preset rechnet und zeigt den Befund, den sein Hilfetext nennt."""

import numpy as np

import kvv_algorithm as A
import kvv_constants as C
import kvv_evaluation as ev
import kvv_presets as P


def _settings(p):
    return ev.Settings(p["groesse"], p["regal"], p["seed"], p["rutschen"], p["n"], p["lerner"], p["hinweis"], p["gewicht"])


def _urteil(name, welt_cache={}):
    """Die feste Regel über die 40 Labyrinthe für das Preset (Messung wie in der App)."""
    s = _settings(C.PRESETS[name])
    if s.rutschen not in welt_cache:
        welt_cache[s.rutschen] = A.feste_welt(10, 22, s.rutschen, n_max=s.n if s.n > 8 else 8)
    welt = welt_cache[s.rutschen]
    r0 = A.messe(welt, s.art, s.tiefe, s.hinweis, s.n, "K0")
    r1 = A.messe(welt, s.art, s.tiefe, s.hinweis, s.n, "K1")
    return r0, r1, ev.urteil(r0, r1)


def test_every_preset_has_help_and_all_keys():
    assert set(C.PRESETS) == set(C.PRESET_HELP)
    for name, preset in C.PRESETS.items():
        assert set(preset) == set(P.PRESET_KEYS), name
        assert C.PRESET_HELP[name]


def test_preset_values_are_inside_the_slider_bounds():
    for name, preset in C.PRESETS.items():
        for key, state_key in P.PRESET_KEYS.items():
            spec = P.SETTING_SPECS[state_key]
            assert spec.lo <= preset[key] <= spec.hi, (name, key)


def test_default_preset_equals_the_default_settings():
    assert _settings(C.PRESETS[next(iter(C.PRESETS))]) == ev.Settings()


def test_setting_specs_cover_every_preset_key():
    assert set(P.PRESET_KEYS.values()) == set(P.SETTING_SPECS)


def test_lerner_hinweis_und_gewicht_passen_zu_ihren_namen():
    assert len(C.LERNER_NAMEN) == len(C.LERNER_ARTEN) == C.LERNER_MAX - C.LERNER_MIN + 1
    assert [ev.Settings(lerner=i).art for i in range(5)] == ["Tabelle", "1-NN", "Baum", "Baum", "Baum"] and [ev.Settings(lerner=i).tiefe for i in (2, 3, 4)] == [3, 5, 8]
    assert C.LERNER_NAMEN[C.DEFAULT_LERNER] == "Tabelle" and ev.Settings(lerner=3).lerner_name == "Baum, Tiefe 5"
    assert [ev.Settings(hinweis=i).hinweis_name for i in range(3)] == ["ohne Hinweis", "letzte Aktion", "Schrittzähler"]
    assert C.GEWICHTE[C.DEFAULT_GEWICHT] == 1.0 and ev.Settings(gewicht=0).w == 0.1 and ev.Settings(gewicht=4).w == 10.0


def test_jedes_preset_rechnet():
    for name, p in C.PRESETS.items():
        a = ev.analysiere(_settings(p))
        assert a.inst.lab.n_zustaende > 2 and np.isfinite(a.r1["regret"]) and len(a.laeufe) == p["n"] and a.spur, name


def test_preset_standardfall_schadet_in_allen_40_labyrinthen():
    r0, r1, u = _urteil("Standardfall: Tabelle, letzte Aktion, mit Rutschen")
    assert (u["art"], u["schlechter"], u["besser"]) == ("schadet", 40, 0) and (ev.zahl(A.mittel(r0)), ev.zahl(A.mittel(r1))) == ("5,08", "13,91")


def test_preset_schaden_unsichtbar_hat_regret_null_und_einen_hohen_eingriffstest():
    r0, r1, u = _urteil("Schaden unsichtbar: ohne Rutschen")
    assert max(abs(x["regret"]) for x in r0 + r1) < 1e-9 and u["art"] == "kein" and ev.zahl(A.mittel(r1, "regret_do")) == "67,54"
    a = ev.analysiere(_settings(C.PRESETS["Schaden unsichtbar: ohne Rutschen"]))
    assert abs(a.r1["regret"]) < 1e-9 and abs(a.r0["regret"]) < 1e-9 and a.r1["regret_do"] > 1.0 and a.r1["emp"] > 0.5


def test_preset_schrittzaehler_schadet_in_allen_40_labyrinthen():
    r0, r1, u = _urteil("Schrittzähler: klarer Schaden")
    assert (u["art"], u["schlechter"], u["besser"]) == ("schadet", 40, 0) and (ev.zahl(A.mittel(r0)), ev.zahl(A.mittel(r1))) == ("5,08", "50,54")


def test_preset_baeume_haben_keinen_klaren_effekt_obwohl_das_mittel_sinkt():
    r0, r1, u = _urteil("Bäume: kein klarer Effekt")
    assert u["art"] == "kein" and u["nur"] == 6 and (u["schlechter"], u["besser"], u["gleich"]) == (6, 6, 28)
    assert (ev.zahl(A.mittel(r0)), ev.zahl(A.mittel(r1))) == ("15,17", "10,66")


def test_preset_1nn_gewicht_schadet_ab_gewicht_1_aber_nicht_bei_kleinem_gewicht():
    p = C.PRESETS["1-NN: Gewicht des Hinweises"]
    assert (p["lerner"], p["hinweis"], p["n"], p["rutschen"], C.GEWICHTE[p["gewicht"]]) == (1, C.ZAEHLER, 3, 10, 1.0)
    welt = A.feste_welt(10, 22, 10, n_max=3)
    r0 = A.messe(welt, "1-NN", 0, C.ZAEHLER, 3, "K0")
    arten = [ev.urteil(r0, A.messe(welt, "1-NN", 0, C.ZAEHLER, 3, "K1", w))["art"] for w in C.GEWICHTE]
    assert arten == ["kein", "kein", "schadet", "schadet", "schadet"]
