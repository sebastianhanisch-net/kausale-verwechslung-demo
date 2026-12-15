"""End-to-end Smoke-Test via Streamlits offiziellem AppTest-Framework: lädt app.py mit den Standardeinstellungen, klickt jeden Preset-Button, fährt jeden Regler an seine
Grenzen und prüft, dass kein Python-Fehler auftritt (insbesondere `StreamlitDuplicateElementId` bei mehreren `st.plotly_chart` ohne eindeutiges key= und
`StreamlitAPIException` bei Reglern mit berechneten Grenzen). Die Messreihen sind in der App mit `st.cache_*` zwischengespeichert; die Läufe teilen sich den Cache."""

import os

from streamlit.testing.v1 import AppTest

import kvv_constants as C

APP_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))  # unter Last (parallele Läufe) reichen 180 s nicht immer; Umgebungsvariable zum Anpassen
AUTOPLAY_MARKER = "▶"  # Auto-Play-Buttons (Animation mit sleep) im Smoke-Test auslassen


def _fresh_app() -> AppTest:
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    return at


def _setze(at, lerner=None, hinweis=None, gewicht=None):
    if lerner is not None:
        at.sidebar.selectbox(key="lerner_select").set_value(lerner)
    if hinweis is not None:
        at.sidebar.selectbox(key="hinweis_select").set_value(hinweis)
    if gewicht is not None:
        at.sidebar.select_slider(key="gewicht_select").set_value(gewicht)
    at.run(timeout=TIMEOUT)
    return at


def test_app_loads_without_exception():
    _fresh_app()


def test_every_button_click_does_not_raise():
    labels = [b.label for b in _fresh_app().button]
    assert labels, "keine Buttons gefunden"
    for index, label in enumerate(labels):
        if AUTOPLAY_MARKER in label:
            continue
        at = _fresh_app()
        at.button[index].click().run(timeout=TIMEOUT)
        assert not at.exception, (label, [str(e) for e in at.exception])


def test_every_slider_at_its_min_and_max_does_not_raise():
    labels = [s.label for s in _fresh_app().slider]
    assert labels, "keine Slider gefunden"
    for index, label in enumerate(labels):
        for edge in ("min", "max"):
            at = _fresh_app()
            slider = at.slider[index]
            value = slider.min if edge == "min" else slider.max
            if isinstance(slider.value, int):
                value = int(value)
            slider.set_value(value).run(timeout=TIMEOUT)
            assert not at.exception, (label, edge, [str(e) for e in at.exception])


def test_jeder_lerner_und_jeder_hinweis_laeuft_durch():
    """Jeder Lerner und jeder Hinweis, ohne die volle Kreuzmatrix (jede Einstellung rechnet die Messreihen neu): alle Lerner mit der letzten Aktion, dazu Tabelle und 1-NN mit dem Schrittzähler (ohne Hinweis und Baum mit Schrittzähler deckt der Test der Ecken ab)."""
    paare = [(i, C.LETZTE) for i in range(C.LERNER_MIN, C.LERNER_MAX + 1)] + [(0, C.ZAEHLER), (1, C.ZAEHLER)]
    for lerner, hinweis in paare:
        at = _setze(_fresh_app(), lerner=lerner, hinweis=hinweis)
        assert not at.exception, (lerner, hinweis, [str(e) for e in at.exception])


def test_gewichtsregler_ist_nur_beim_1nn_mit_hinweis_aktiv_und_die_grenzen_laufen():
    at = _fresh_app()
    assert at.sidebar.select_slider(key="gewicht_select").disabled                        # Standard: Tabelle
    at = _setze(at, lerner=1)
    assert not at.sidebar.select_slider(key="gewicht_select").disabled
    at = _setze(at, hinweis=C.OHNE)
    assert at.sidebar.select_slider(key="gewicht_select").disabled
    at = _setze(at, hinweis=C.ZAEHLER)
    for g in (C.GEWICHT_MIN, C.GEWICHT_MAX):
        at = _setze(at, gewicht=g)
        assert not at.exception, (g, [str(e) for e in at.exception])


def test_alle_regler_zugleich_am_minimum_und_am_maximum():
    """Eckfall-Matrix (DEMO-PLAYBOOK §1d): die Kombination aller Minima und aller Maxima der Seitenleiste."""
    for kante in ("min", "max"):
        at = _fresh_app()
        for s in at.sidebar.slider:
            s.set_value(s.min if kante == "min" else s.max)
        at.sidebar.selectbox(key="lerner_select").set_value(C.LERNER_MIN if kante == "min" else C.LERNER_MAX)
        at.sidebar.selectbox(key="hinweis_select").set_value(C.HINWEIS_MIN if kante == "min" else C.HINWEIS_MAX)
        at.run(timeout=TIMEOUT)
        assert not at.exception, (kante, [str(e) for e in at.exception])


def test_die_seite_zeigt_alle_abschnitte_und_verdikte():
    at = _fresh_app()
    ueberschriften = [m.value for m in at.markdown]
    assert any(u.startswith("## 1️⃣ Tabelle mit dem Hinweis „letzte Aktion“ nach 3 Läufen des Experten") for u in ueberschriften)
    namen = [s.value for s in at.subheader]
    assert namen == ["🔬 Experiment: Schadet der Hinweis?", "📉 Was zeigt die Trefferquote?", "🩹 Abhilfen: was kostet es, den Schaden zu beheben?", "🧭 Brücke zu den kausalen Diagrammen", "🚧 Wo die Annahmen enden"]
    assert [e.label for e in at.expander] == ["So ist die Demo aufgebaut", "🧮 Beispiel von Hand: ein Gang aus drei Feldern", "📐 Mathematische Formulierung"]
    assert len(at.metric) == 4 and len(at.warning) + len(at.info) + len(at.success) >= 4


def test_ohne_hinweis_zeigt_die_experimente_nur_den_hinweis_auf_die_auswahl():
    at = _setze(_fresh_app(), hinweis=C.OHNE)
    assert not at.exception and any("Hinweis" in i.value for i in at.info)
