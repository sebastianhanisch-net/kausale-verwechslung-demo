"""Kausale Verwechslung: Wann schadet ein Hinweis? - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Fünftes Stück der Reihe „Imitation Learning“. Ein Lerner lernt aus Läufen eines Experten im Labyrinth; im Anzeigefeld des Roboters steht ein Hinweis (seine letzte Aktion oder die Zahl der
bisherigen Schritte), den der Experte nicht benutzt. Die Demo misst, wann der Hinweis dem Lerner schadet, und was dagegen hilft.

Lauffähig mit: streamlit run app.py
"""

import numpy as np
import streamlit as st

import bewertung as B
import kvv_algorithm as A
import kvv_constants as C
import kvv_evaluation as ev
from kvv_layout import dunkles_design, kopf_css
from kvv_presets import (
    bounds,
    init_session_state_defaults,
    load_permalink_settings,
    randomize_seed,
    sidebar_presets,
    sync_query_params,
)
from kvv_visualization import build_balken, build_dagger, build_karte, build_kurven, build_streuung

st.set_page_config(page_title="Kausale Verwechslung: Wann schadet ein Hinweis? – Sebastian Hanisch", layout="wide")


# Die Messreihen laufen fest im 10 × 10-Labyrinth mit 22 % Regalen (40 feste Labyrinthe); aus der Seitenleiste gehen nur Rutschen, Hinweis, Lerner, N und das Gewicht ein.
@st.cache_resource(show_spinner=False, max_entries=24)
def _analyse(settings):
    return ev.analysiere(settings)


@st.cache_resource(show_spinner=False, max_entries=4)
def _welt(rutschen):
    return A.feste_welt(C.DEFAULT_GROESSE, C.DEFAULT_REGAL, rutschen)


@st.cache_resource(show_spinner=False, max_entries=12)
def _experiment(rutschen, lerner, hinweis, n, gewicht):
    s = ev.Settings(rutschen=rutschen, lerner=lerner, hinweis=hinweis, n=n, gewicht=gewicht)
    welt = _welt(rutschen)
    return tuple(A.messe(welt, s.art, s.tiefe, hinweis, n, k, s.w) for k in ("K0", "K1", "K2"))


@st.cache_resource(show_spinner=False, max_entries=8)
def _kurve(rutschen, lerner, hinweis, gewicht):
    s = ev.Settings(rutschen=rutschen, lerner=lerner, hinweis=hinweis, gewicht=gewicht)
    welt = _welt(rutschen)
    return {n: tuple(A.messe(welt, s.art, s.tiefe, hinweis, n, k, s.w) for k in ("K0", "K1", "K2")) for n in C.NS}


@st.cache_resource(show_spinner=False, max_entries=8)
def _dagger(rutschen, lerner, hinweis, gewicht):
    s = ev.Settings(rutschen=rutschen, lerner=lerner, hinweis=hinweis, gewicht=gewicht)
    welt = _welt(rutschen)
    return A.messe_dagger(welt, s.art, s.tiefe, hinweis, False), A.messe_dagger(welt, s.art, s.tiefe, hinweis, True, w=s.w)


@st.cache_resource(show_spinner=False, max_entries=8)
def _eingriffe(rutschen, lerner, hinweis, n, gewicht):
    s = ev.Settings(rutschen=rutschen, lerner=lerner, hinweis=hinweis, n=n, gewicht=gewicht)
    welt = _welt(rutschen)
    return A.messe(welt, s.art, s.tiefe, hinweis, n, "K1", s.w, extra="iv1"), A.messe(welt, s.art, s.tiefe, hinweis, n, "K1", s.w, extra="iv4")


@st.cache_resource(show_spinner=False, max_entries=8)
def _frisch(rutschen, lerner, hinweis, n, gewicht):
    s = ev.Settings(rutschen=rutschen, lerner=lerner, hinweis=hinweis, n=n, gewicht=gewicht)
    welt = _welt(rutschen)
    return tuple(A.messe_frisch(welt, s.art, s.tiefe, hinweis, n, k, s.w) for k in ("K0", "K1"))


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in kvv_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🧩 Kausale Verwechslung: Wann schadet ein Hinweis?")
st.markdown(
    """
Ein Roboter lernt aus den Läufen eines Experten, welche Richtung er auf welchem Feld wählt. Im **Anzeigefeld** des Roboters steht zusätzlich ein **Hinweis**, den der Experte gar nicht benutzt:
seine **letzte Aktion** oder die **Zahl der bisherigen Schritte**. In den Demonstrationen läuft der Hinweis aber im **Gleichschritt** mit der Aktion. Die Kernfrage:
**Wann schadet ein solcher Hinweis, wenn der Lerner im Einsatz aus dem Gleichschritt gerät?** Gemessen wird das über 40 feste Labyrinthe, mit einer festen Regel für „schadet“, „hilft“ und „kein klarer Effekt“.
Dies ist das fünfte Stück einer Reihe zum **Lernen aus Demonstrationen** (Imitation Learning); es baut auf „Verhaltensklonen“, „Verteilungsverschiebung“, „DAgger“ und „Wie viele Demonstrationen reichen?“ auf.

Weiter unten: das **Experiment über 40 Labyrinthe**, die **Trefferquote auf frischen Demonstrationen**, die **Abhilfen** (mehr Läufe, DAgger, Eingriffe) mit den Etiketten als Währung, eine **🧭 Brücke zu den kausalen Diagrammen**,
ein **🧮 Beispiel von Hand**, **🚧 Wo die Annahmen enden** und **📐 Mathematische Formulierung**.
"""
)

with st.expander("So ist die Demo aufgebaut", expanded=True):
    st.markdown(
        """
1. **Der Experte** (Value Iteration, γ = 0,99) wählt die Richtung nur nach dem **Feld**. Der Lerner (Tabelle, 1-NN oder flacher Baum) bekommt dagegen **(Feld, Hinweis)** als Eingabe. Im Einsatz zeigt der Hinweis den **eigenen** Verlauf des Lerners.
2. **Drei Bedingungen** für die Daten: **K0** ohne Hinweis, **K1** der Hinweis aus den Läufen des Experten (der Gleichschritt), **K2** ein zufällig gesetzter Hinweis im Datensatz (**Platzhalter**: derselbe Eingang, aber ohne Zusammenhang mit der Aktion).
3. **Rutschen** bringt den Lerner aus dem Gleichschritt: Mit Rutschen steht er manchmal auf einem Feld mit einem Hinweis, den er in den Demonstrationen nie gesehen hat. Ohne Rutschen läuft der Lerner (Tabelle, 1-NN, Baum Tiefe 8) den Weg des Experten, und der Hinweis passt zu den Demonstrationen; die flachen Bäume (Tiefe 3 und 5) weichen auch ohne Rutschen vom Weg ab (Regret 55,60 bzw. 23,25 ohne Hinweis).
4. **Gemessen wird der Regret** gegen den Experten, exakt aus Zustandsverteilungen. Der **Eingriffstest** setzt den Hinweis bei jedem Schritt zufällig (gleichverteilt) und fragt damit: Folgt der Lerner dem Hinweis? Die **Empfindlichkeit** ist der Anteil der Besuche des Experten auf Feldern,
   auf denen die Wahl des Lerners vom Hinweis abhängt. Beides sind eigene Maße dieser Demo.
5. **Die Regel** (vorab festgelegt): Der Hinweis **schadet**, wenn der Regret im Mittel um mehr als 1,0 größer ist **und** in mindestens 30 von 40 Labyrinthen um mehr als 1,0 größer; **hilft** entsprechend umgekehrt; sonst **kein klarer Effekt**.
   Es ist eine Einstufung, kein Signifikanztest.

*Abgrenzung:* Der Hinweis ist ein Merkmal im Anzeigefeld, kein Bild; der Nachbau ist eine Analogie zur Arbeit von de Haan, Jayaraman und Levine (2019), in der die Ursachen verdeckt in einem hochdimensionalen Zustand stecken. Hier steht dem Lerner jedes Merkmal offen.
        """
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("🗺️ Labyrinth")
    groesse = st.slider("Kantenlänge des gezeigten Rasters", *bounds("groesse_slider"), key="groesse_slider",
                        help="Betrifft nur das gezeigte Labyrinth (Abschnitt 1). Die Messreihen laufen fest im 10 × 10-Raster mit 22 % Regalen.")
    regal = st.slider("Regale in % der Felder (gezeigtes Raster)", *bounds("regal_slider"), key="regal_slider",
                      help="Betrifft nur das gezeigte Labyrinth (Abschnitt 1): Wahrscheinlichkeit, mit der ein Feld ein Regal ist. Ein Labyrinth wird so lange neu gezogen, bis die Packstation erreichbar ist.")
    rutschen = st.slider("Rutschen in % der Schritte", *bounds("rutschen_slider"), key="rutschen_slider",
                         help="Mit dieser Wahrscheinlichkeit läuft der Roboter statt in die gewählte Richtung in eine der beiden Querrichtungen (je die Hälfte). Das bringt den Lerner aus dem Gleichschritt mit den Demonstrationen. Gilt für das gezeigte Labyrinth und die Messreihen.")
    seed = st.number_input("Zufalls-Seed des gezeigten Labyrinths", *bounds("seed_input"), key="seed_input", step=1)
    st.button("🎲 Neues Labyrinth", width="stretch", on_click=randomize_seed)
    st.header("🧩 Hinweis, Lerner und Demonstrationen")
    hinweis = st.selectbox("Hinweis im Anzeigefeld", options=list(range(C.HINWEIS_MIN, C.HINWEIS_MAX + 1)), format_func=lambda i: C.HINWEIS_NAMEN[i], key="hinweis_select",
                           help="Letzte Aktion: die Richtung, die der Roboter im Schritt davor gewählt hat (am Start „keine“). Schrittzähler: die Zahl der bisherigen Schritte. Der Experte benutzt beides nicht; der Lerner bekommt es als zusätzliche Eingabe.")
    lerner = st.selectbox("Lerner", options=list(range(C.LERNER_MIN, C.LERNER_MAX + 1)), format_func=lambda i: C.LERNER_NAMEN[i], key="lerner_select",
                          help="Tabelle: merkt sich die Richtung je (Feld, Hinweis), auf nie gesehenen Eingaben wählt sie zufällig. 1-NN: Richtung der nächsten gesehenen Eingabe. Baum: Entscheidungsbaum auf Zeile, Spalte und Hinweis.")
    n = st.slider("Läufe des Experten N", *bounds("n_slider"), key="n_slider", help="Aus wie vielen Läufen des Experten der Lerner lernt. Die Kurve über N rechnet immer N = 1, 3, 8, 21 und 55.")
    gewicht_aktiv = lerner == 1 and hinweis != C.OHNE
    gewicht = st.select_slider("Gewicht des Hinweises im 1-NN", options=list(range(C.GEWICHT_MIN, C.GEWICHT_MAX + 1)), format_func=lambda i: ev.zahl(C.GEWICHTE[i], 1), key="gewicht_select",
                               disabled=not gewicht_aktiv,
                               help="Nur beim 1-NN mit Hinweis wirksam (sonst ausgegraut): Abstand zweier Eingaben = Manhattan-Abstand der Felder + Gewicht · Unterschied der Hinweise (letzte Aktion: 0 oder 1; Schrittzähler: Differenz der Schrittzahlen).")

sync_query_params({"groesse_slider": int(groesse), "regal_slider": int(regal), "seed_input": int(seed), "rutschen_slider": int(rutschen), "n_slider": int(n),
                   "lerner_select": int(lerner), "hinweis_select": int(hinweis), "gewicht_select": int(gewicht)})

settings = ev.Settings(int(groesse), int(regal), int(seed), int(rutschen), int(n), int(lerner), int(hinweis), int(gewicht))
# Das Gewicht wirkt nur beim 1-NN mit Hinweis: sonst gilt der Standard, damit die Messreihen nicht ohne Grund neu gerechnet werden.
gw = settings.gewicht if gewicht_aktiv else C.DEFAULT_GEWICHT
a = _analyse(ev.Settings(settings.groesse, settings.regal, settings.seed, settings.rutschen, settings.n, settings.lerner, settings.hinweis, gw))
lab = a.inst.lab
S = lab.n_zustaende
mit_hinweis = settings.hinweis != C.OHNE

# --- 1. Ein Labyrinth ------------------------------------------------------------------------------------------------------------------------

st.markdown(f"## 1️⃣ {settings.lerner_name} {'ohne Hinweis' if not mit_hinweis else 'mit dem Hinweis „' + settings.hinweis_name + '“'} nach {ev.laeufe_dativ(settings.n)}")
richtig = a.gewaehlt == a.inst.aktion
farben = [C.COLOR_UNBEKANNT if a.unbekannt[s] else (C.COLOR_RICHTIG if richtig[s] else C.COLOR_FALSCH) for s in range(S)]
h_art = settings.hinweis if mit_hinweis else C.LETZTE
hinweis_texte = [ev.hinweis_text(z[2], h_art) for z in a.spur]
st.plotly_chart(build_karte(lab, a.besuche, a.gewaehlt, farben, a.unbekannt, a.spur, hinweis_texte), width="stretch", key="karte")
st.caption(
    f"Hellblau: Felder, die der Lerner im Einsatz im Mittel mindestens {ev.zahl(C.BESUCH_MARKE, 1)}-mal je Lauf besucht (die Schwelle bestimmt nur die Darstellung). "
    "Pfeile: die Aktion, die der Lerner im Einsatz auf dem Feld am häufigsten wählt (**grün** wie der Experte, **rot** anders, graues „?“: wählt gleichverteilt). "
    "Gepunktete Linie: **ein** Lauf des Lerners; beim Überfahren der Punkte steht der Hinweis im Anzeigefeld des Roboters in diesem Schritt."
)
m1, m2, m3, m4 = st.columns(4)
m1.metric("Regret mit Hinweis" if mit_hinweis else "Regret", ev.zahl(a.r1["regret"]), delta=f"Ausfall: {'ja' if a.r1['ausfall'] else 'nein'}", delta_color="off")
m2.metric("Regret ohne Hinweis", ev.zahl(a.r0["regret"]), delta=f"{ev.laeufe_text(settings.n)}", delta_color="off")
m3.metric("Regret im Eingriffstest", ev.zahl(a.r1["regret_do"]), delta="Hinweis bei jedem Schritt zufällig gesetzt", delta_color="off")
m4.metric("Empfindlichkeit", ev.prozent(a.r1["emp"]), delta="Besuche auf Feldern, wo die Wahl am Hinweis hängt", delta_color="off")
kind, text = ev.verdict_einzeln(settings, a.r0, a.r1)
getattr(st, kind)(text)
if a.spur:
    st.markdown("**Die ersten Schritte dieses Laufs**")
    st.dataframe(ev.spur_zeilen(a, h_art), hide_index=True, width="stretch", height=min(35 * (min(len(a.spur), C.SPUR_ZEILEN) + 1) + 3, 460))

st.markdown("---")

# --- 2. Experiment ----------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment: Schadet der Hinweis?")
welt = _welt(settings.rutschen)
st.caption(
    f"{len(welt)} feste Labyrinthe (Zufalls-Seeds {C.SWEEP_SEEDS[0]} bis {C.SWEEP_SEEDS[-1]}), **fest** 10 × 10 mit 22 % Regalen, Rutschen {settings.rutschen} % aus der Seitenleiste; in jedem lernt {settings.lerner_name} "
    f"aus den ersten {settings.n} Läufen des Experten (die Datensätze wachsen ineinander). Ein **Ausfall** ist ein Regret über {B.AUSFALL_SCHWELLE:.0f} (eine Messkonvention dieser Linie, keine Größe aus der Literatur)."
)
if mit_hinweis:
    with st.spinner("Rechne die 40 Labyrinthe …"):
        r0, r1, r2 = _experiment(settings.rutschen, settings.lerner, settings.hinweis, settings.n, gw)
    BED = (("K0: ohne Hinweis", r0), ("K1: Hinweis wie in den Demos", r1), ("K2: Hinweis zufällig im Datensatz (Platzhalter)", r2))
    tabelle = [{"Bedingung": name, "Regret im Mittel": ev.zahl(A.mittel(r)), "Median": ev.zahl(float(np.median([x["regret"] for x in r]))), "Ausfälle": f"{sum(x['ausfall'] for x in r)} von {len(r)}",
                "Regret im Eingriffstest": ev.zahl(A.mittel(r, "regret_do")), "Empfindlichkeit": ev.prozent(A.mittel(r, "emp")), "Etiketten (Mittel)": ev.zahl(A.mittel(r, "etiketten"), 1)} for name, r in BED]
    st.dataframe(tabelle, hide_index=True, width="stretch")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Je Labyrinth: ohne Hinweis gegen mit Hinweis**")
        st.plotly_chart(build_streuung([x["regret"] for x in r0], [x["regret"] for x in r1]), width="stretch", key="streuung")
    with c2:
        st.markdown("**Regret im Mittel über die Zahl der Läufe N**")
        with st.spinner("Rechne die Kurve über N …"):
            kurve = _kurve(settings.rutschen, settings.lerner, settings.hinweis, gw)
        st.plotly_chart(build_kurven(C.NS, [("K0 ohne Hinweis", C.COLOR_K0, [A.mittel(kurve[k][0]) for k in C.NS]), ("K1 Hinweis wie in den Demos", C.COLOR_K1, [A.mittel(kurve[k][1]) for k in C.NS]),
                                            ("K2 zufälliger Hinweis", C.COLOR_K2, [A.mittel(kurve[k][2]) for k in C.NS])], markiere=settings.n), width="stretch", key="kurve")
    kind, text = ev.verdict_experiment(settings, r0, r1, r2)
    getattr(st, kind)(text)
    st.caption(
        "Die Einstufung folgt der festen Regel oben (Schwelle 1,0 im Regret, mindestens 30 von 40 Labyrinthen), nicht einem Test. **K2** zeigt, was ein Merkmal ohne Gleichschritt anrichtet: Bei sehr wenigen Läufen kann der mittlere Regret von K2 auch dort deutlich über dem ohne Hinweis liegen, "
        "wo der echte Hinweis keinen klaren Effekt hat (README: 1-NN, letzte Aktion, ein Lauf). Ob K2 und K1 dieselbe Ursache haben, ist nicht gemessen (eine Deutung: Überanpassung an ein Rauschmerkmal, ebenfalls nicht gemessen). Der Eingriffstest und die Empfindlichkeit gelten für den Lerner dieser Einstellung."
    )
else:
    r0, r1, r2, kurve = None, None, None, None
    with st.spinner("Rechne die 40 Labyrinthe …"):
        ohne = A.messe(welt, settings.art, settings.tiefe, C.LETZTE, settings.n, "K0")
    st.info(ev.verdict_experiment(settings, ohne, ohne, ohne)[1])

st.markdown("---")

# --- 3. Trefferquote --------------------------------------------------------------------------------------------------------------------------

st.subheader("📉 Was zeigt die Trefferquote?")
if mit_hinweis:
    with st.spinner("Rechne die Trefferquoten …"):
        f0, f1 = _frisch(settings.rutschen, settings.lerner, settings.hinweis, settings.n, gw)
    st.caption(
        f"Trefferquote = mittlere Wahrscheinlichkeit, mit der die Politik die Aktion des Experten wählt. **Training**: die Beispiele, aus denen gelernt wurde. **Frisch**: {C.N_FRISCH} weitere Läufe des Experten "
        f"(anderer Zufalls-Seed), mit dem Hinweis wie im Gleichschritt. Mittel über {len(f0)} Labyrinthe, {ev.laeufe_text(settings.n)}, {settings.lerner_name}, Rutschen {settings.rutschen} %."
    )
    st.dataframe([{"Bedingung": name, "Trefferquote Training": ev.zahl(A.mittel(f, "training"), 4), "Trefferquote frisch": ev.zahl(A.mittel(f, "frisch"), 4), "Regret im Mittel": ev.zahl(A.mittel(f, "regret"))}
                  for name, f in (("K0: ohne Hinweis", f0), ("K1: Hinweis wie in den Demos", f1))], hide_index=True, width="stretch")
    kind, text = ev.verdict_treffer(settings, f0, f1)
    getattr(st, kind)(text)
else:
    st.info("Ohne Hinweis gibt es hier nichts zu vergleichen. Wähle einen Hinweis.")

st.markdown("---")

# --- 4. Abhilfen ------------------------------------------------------------------------------------------------------------------------------

st.subheader("🩹 Abhilfen: was kostet es, den Schaden zu beheben?")
st.caption(
    "Die Währung sind die **Etiketten**: beschriftete Beispiele, die der Experte liefert. **Mehr Läufe**: N = 55 statt der gewählten Zahl. **DAgger**: zehn Runden, in jeder läuft der Lerner allein (mit seinem eigenen Hinweis), und der Experte nennt die Aktion der besuchten Felder. "
    "**Eingriffe**: zu den Daten kommen Beispiele mit **gesetztem** Hinweis, die der Experte beschriftet (er nennt die Aktion des Feldes): **iv1** je Beispiel ein Zusatzbeispiel mit zufälligem Hinweis, **iv4** je besuchtem Feld alle Hinweise "
    "(letzte Aktion: vier; Schrittzähler: alle Schrittzahlen 0 bis T − 1). Das ist eine einfachere eigene Form, **nicht** die gezielten Interventionen der Arbeit. **Hinweis weglassen** ist K0."
)
if mit_hinweis:
    with st.spinner("Rechne DAgger und die Eingriffe …"):
        d0, d1 = _dagger(settings.rutschen, settings.lerner, settings.hinweis, gw)
        iv1, iv4 = _eingriffe(settings.rutschen, settings.lerner, settings.hinweis, settings.n, gw)
    zeilen = ev.abhilfen_zeilen(settings.n, r0, r1, kurve, d0, d1, iv1, iv4)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Regret im Mittel, mit den Etiketten**")
        st.plotly_chart(build_balken([z["name"] for z in zeilen], [z["regret"] for z in zeilen], [z["farbe"] for z in zeilen], [z["etiketten"] for z in zeilen]), width="stretch", key="balken")
    with c2:
        st.markdown("**DAgger: Regret im Mittel je Runde**")
        st.plotly_chart(build_dagger(C.RUNDEN, [("ohne Hinweis", C.COLOR_K0, [A.mittel([x[k][1] for x in d0]) for k in C.RUNDEN]),
                                                ("mit Hinweis", C.COLOR_K1, [A.mittel([x[k][1] for x in d1]) for k in C.RUNDEN])]), width="stretch", key="dagger")
    st.dataframe([{"Abhilfe": z["name"], "Regret im Mittel": ev.zahl(z["regret"]), "Ausfälle": f"{z['ausfall']} von {len(r1)}", "Etiketten (Mittel)": ev.zahl(z["etiketten"], 1),
                   "Vergleich ohne Hinweis": ev.zahl(z["referenz"]), "Abstand": ev.zahl(z["abstand"])} for z in zeilen], hide_index=True, width="stretch")
    kind, text = ev.verdict_abhilfen(zeilen)
    getattr(st, kind)(text)
    st.caption("„Vergleich ohne Hinweis“: derselbe Weg ohne Hinweis (K0 mit denselben Läufen bzw. DAgger ohne Hinweis); „Abstand“ = Regret der Abhilfe minus diesem Vergleich. Etiketten sind nicht überall gleich viel wert: Bei den Eingriffen beschriftet der Experte Felder, die er nie besucht hat.")
else:
    st.info("Ohne Hinweis gibt es hier nichts zu beheben. Wähle einen Hinweis.")

st.markdown("---")

# --- Brücke -----------------------------------------------------------------------------------------------------------------------------------

st.subheader("🧭 Brücke zu den kausalen Diagrammen")
st.markdown(
    """
Der Hinweis hängt in den Demonstrationen mit der Aktion zusammen, ohne sie zu verursachen: Der Experte benutzt ihn nicht, er sieht nur das Feld. Gegeben das Feld ist die nächste Aktion des Experten
unabhängig vom Hinweis; die Verbindung läuft über das Feld (letzte Aktion → Feld → nächste Aktion). Wer den Hinweis trotzdem als Eingabe nimmt, lernt einen Zusammenhang, den ein **Eingriff** zerstört:
Der **Eingriffstest** oben stellt die Frage „Was passiert, wenn der Hinweis gesetzt statt beobachtet wird?“. Ob der Lerner ihn besteht, ist die Messung dieser Demo (Empfindlichkeit und Regret im Eingriffstest), keine Aussage aus der Literatur.

In der Linie **Kausale Diagramme und Adjustierung** der Konzepte-Reihe gibt es dazu: [Konfundierung: Beobachten ist nicht Eingreifen](https://sebastianhanisch-konfundierung-demo.streamlit.app/) (erstes Stück),
[Das Diagramm lesen: d-Separation](https://sebastianhanisch-d-separation-demo.streamlit.app/) (zweites Stück), [Schlechte Kontrollen](https://sebastianhanisch-schlechte-kontrollen-demo.streamlit.app/) (viertes Stück)
und [LiNGAM und invariante Kausalvorhersage](https://sebastianhanisch-lingam-icp-demo.streamlit.app/) (fünfzehntes Stück; dort Umgebungen mit Eingriffen). Die Linie als Ganzes: [Kausale Diagramme](https://sebastianhanisch.net/konzepte-kausale-diagramme.html).
    """
)

st.markdown("---")

# --- Von Hand ---------------------------------------------------------------------------------------------------------------------------------

with st.expander("🧮 Beispiel von Hand: ein Gang aus drei Feldern"):
    st.markdown(
        """
Ein **Gang** aus drei Feldern: Start, Mitte, Ziel (1 × 3), Rutschen $p = \\tfrac1{10}$, Horizont $T = 4$. Gewählt wird eine der vier Richtungen; mit je $\\tfrac1{20}$ rutscht der Roboter in eine der beiden Querrichtungen. Wand und Rand halten ihn fest, im Ziel endet der Lauf.
Der Experte läuft immer nach Osten: $V_k$ sei sein Wert mit $k$ Schritten übrig, $V_1(\\text{Mitte}) = 8$, $V_2(\\text{Mitte}) = 8{,}8$, $V_2(\\text{Start}) = 6{,}1$, $V_3(\\text{Start}) = 7{,}53$ und
die Rückgabe $J^* = V_4(\\text{Start}) = \\tfrac{1549}{200} = 7{,}745$. Ein Lauf des Experten ohne Rutscher ist (Start, Osten), (Mitte, Osten).

* **Ohne Hinweis** kennt die Tabelle beide Felder und ist der Experte: Regret 0.
* **Hinweis „letzte Aktion“:** Gesehen sind nur (Start, keine) → Osten und (Mitte, Osten) → Osten. Rutscht der Roboter im ersten Schritt (Wahrscheinlichkeit $\\tfrac1{10}$), steht er danach wieder am Start, aber mit dem Hinweis „Osten“:
  diese Eingabe hat die Tabelle nie gesehen, und sie wählt gleichverteilt. Der Regret ist deshalb $\\tfrac1{10} \\cdot (V_3(\\text{Start}) - W)$, mit $W$ dem Wert der Tabelle in (Start, Osten) bei drei Schritten übrig.
* **$W$ von Hand** ($m_k = V_k(\\text{Mitte})$ mit der gesehenen Eingabe, $u_k$ der Wert in der Mitte mit einem Hinweis, den die Tabelle nie sah, $a_k$ der Wert am Start, wo sie immer gleichverteilt wählt):
  $m_1 = 8$, $m_2 = 8{,}8$; $u_1 = 1{,}5$, $u_2 = 2{,}1625$; $a_1 = -1$, $a_2 = 0{,}0875$; dann $W = a_3 = -1 + \\tfrac14 (0{,}9\\, m_2 + 0{,}1\\, a_2) + \\tfrac12 (0{,}05\\, u_2 + 0{,}95\\, a_2) + \\tfrac14 a_2 = 1{,}0996875 = \\tfrac{3519}{3200}$.
* **Regret mit der letzten Aktion** $= \\tfrac1{10} \\cdot (7{,}53 - \\tfrac{3519}{3200}) = \\tfrac{20577}{32000} \\approx 0{,}6430$. Mit dem Schrittzähler als Hinweis $\\tfrac{2429}{1600} \\approx 1{,}5181$. Im **Eingriffstest** (letzte Aktion bei jedem Schritt zufällig gesetzt) $\\approx 8{,}1002$.

Der Test `tests/test_algorithm.py` rechnet das mit Brüchen unabhängig vom Kern nach und vergleicht mit den Gleitkommazahlen der App.
        """
    )

# --- Grenzen --------------------------------------------------------------------------------------------------------------------------------

st.subheader("🚧 Wo die Annahmen enden")
st.markdown(
    """
| Annahme | Was passiert, wenn sie verletzt ist | Wer setzt an |
|---|---|---|
| **Ein Hinweis, der mit der Aktion läuft, schadet immer** | Nicht gemessen: Bei den Bäumen (Tiefe 3, 5, 8) ergibt die feste Regel in allen gemessenen Fällen keinen klaren Effekt, und der Hinweis senkt den mittleren Regret in einem Fall (Baum Tiefe 5 mit der letzten Aktion ohne Rutschen: 23,25 → 12,50), getragen von 6 von 40 Labyrinthen; nach der festen Regel ist das „kein klarer Effekt“. Ohne Rutschen bleibt der Schaden bei der Tabelle unsichtbar (Regret 0,00 in allen 40 Labyrinthen), obwohl sie dem Hinweis folgt (Regret im Eingriffstest 67,54 bei der letzten Aktion, 71,57 beim Schrittzähler). | – |
| **Der Hinweis ist ein Merkmal im Anzeigefeld** | In der Arbeit stecken die Ursachen verdeckt in Bildern; hier steht dem Lerner jedes Merkmal offen. Der Schrittzähler kommt in der Arbeit nicht vor. | – |
| **Rutschen als einzige Störung** | Gemessen ist nur Rutschen (Übergangsrauschen); andere Wege aus dem Gleichschritt sind nicht untersucht. | – |
| **Eingriffe wie in der Arbeit** | Unsere Eingriffe (iv1, iv4) sind eine einfachere eigene Form: Der Experte beschriftet Felder mit gesetztem Hinweis, ohne dass ein Graph gelernt wird. | – |
| **Ein Labyrinthtyp** | 10 × 10 mit 22 % Regalen, 40 feste Labyrinthe; kein Signifikanztest; keine Aussage über neuronale Netze oder Bilder. | – |
| **Eigene Maße** | „Empfindlichkeit“ und der Eingriffstest sind Maße dieser Demo; „Ausfall“ (Regret über 5) ist eine Messkonvention. | – |
"""
)

st.markdown("---")

with st.expander("📐 Mathematische Formulierung"):
    st.markdown(
        r"""
**Gegeben und gesucht.** Gegeben sind das Labyrinth (Übergänge $P(t \mid s, a)$, Belohnung $r(s, a)$) und der Experte $\pi^*(s)$, der nur das Feld $s$ liest. Zusätzlich gibt es einen **Hinweis** $l_t$: die letzte Aktion $l_t = a_{t-1}$ (am Start „keine“)
oder die Zahl der bisherigen Schritte $l_t = t$. Der Lerner sieht die Tripel $(s, l, a)$ aus den Läufen des Experten und lernt $\hat\pi(a \mid s, l)$. Gesucht ist der Regret $J_T(\pi^*) - J_T(\hat\pi)$ im Einsatz, in dem $l_t$ aus dem **eigenen** Verlauf des Lerners entsteht.

**Confounder.** Nach de Haan, Jayaraman und Levine (2019, Abschnitt 3) ist $Z^t = [X^{t-1}, A^{t-1}]$ ein Confounder: Er hängt mit der Expertenaktion $A^t$ zusammen, sodass Störvariablen in den Demonstrationen mit $A^t$ korreliert sein können; im Einsatz
bestimmt die Aktion des Lerners $Z^t$ und $X^t$ (Verteilungsverschiebung). Dort steht die Voraussetzung entflochtener Zustandsdimensionen, von denen eine unbekannte Teilmenge kausal ist. Proposition 1 (Anhang B) ist eine Identifikationsaussage: Unter Treue und übereinstimmenden
Interventionsanfragen $p(A \mid \mathrm{do}(X))$ stimmen die Graphen von Experte und Lerner überein; eine Zahl ist daraus nicht abgeleitet, und diese Demo testet sie nicht.

**Exakte Bewertung.** Beim Hinweis „letzte Aktion“ wird die Verteilung $d_t(s, l)$ fortgeschrieben: $w_t(s, a) = \sum_l d_t(s, l)\, \hat\pi(a \mid s, l)$ und $d_{t+1}(s', a) = \sum_s w_t(s, a)\, P(s' \mid s, a)$.
Beim Schrittzähler genügt $d_t(s)$ mit $\hat\pi(\cdot \mid s, t)$. Der Regret ist $J_T(\pi^*) - \sum_t \sum_{s,a} w_t(s, a)\, r(s, a)$.

**Eingriffstest.** Wird der Hinweis bei jedem Schritt unabhängig gleichverteilt gesetzt, ist die Politik eine gewöhnliche Politik auf dem Feld: $\bar\pi(a \mid s) = \tfrac14 \sum_{l=0}^{3} \hat\pi(a \mid s, l)$ (letzte Aktion, ohne „keine“)
bzw. $\tfrac1T \sum_{t=0}^{T-1} \hat\pi(a \mid s, t)$ (Schrittzähler). Der **Regret im Eingriffstest** ist $J_T(\pi^*) - J_T(\bar\pi)$. Die **Empfindlichkeit** ist der Anteil der Besuche des Experten vor dem Ziel auf Feldern, auf denen $\hat\pi(\cdot \mid s, l)$ von $l$ abhängt.

**Regel.** Mit $\bar R_0, \bar R_1$ dem mittleren Regret ohne bzw. mit Hinweis und $k_+$ der Zahl der Labyrinthe, in denen der Regret mit Hinweis um mehr als 1,0 größer ist (ebenso $k_-$ für kleiner):
schadet, wenn $\bar R_1 - \bar R_0 > 1{,}0$ und $k_+ \ge 30$; hilft, wenn $\bar R_1 - \bar R_0 < -1{,}0$ und $k_- \ge 30$; sonst kein klarer Effekt. Das ist eine Einstufung, kein Test.

**Literatur.** de Haan, Jayaraman und Levine (2019), „Causal Confusion in Imitation Learning“ (NeurIPS 2019, arXiv 1905.11979): Abschnitt 3 (Confounder), Abschnitt 3.2 (die vorherige Aktion als Teil des Zustands gibt schlechtere Ergebnisse; in Pong ein niedrigerer Validierungsverlust bei schlechterer Belohnung),
Abschnitt 4 (gezielte Interventionen als Abhilfe). Gelesen wurden die Abschnitte 3 bis 6 und die Anhänge A und B in einer Wiedergabe durch ein Abrufwerkzeug (kein Wortlaut); Abbildungen und Zahlen der Anhänge wurden nicht gelesen. Die Zahlen dieser Demo stammen aus eigener Messung.
        """
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)
