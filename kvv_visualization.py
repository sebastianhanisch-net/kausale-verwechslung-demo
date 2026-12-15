"""Plotly-Abbildungen. Alle Achsen sind gesperrt (fixedrange), damit Touch-Geräte beim Scrollen nicht am Diagramm hängen bleiben."""

import numpy as np
import plotly.graph_objects as go

import bewertung as B
import kvv_constants as C
from labyrinth import AKTION_NAMEN, AKTION_PFEILE

# 0 frei, 1 Regal, 2 nie erreichbare freie Zelle, 3 Feld, das der Lerner im Einsatz besucht
_FELDER = [[0.0, C.COLOR_FREI], [0.25, C.COLOR_FREI], [0.25, C.COLOR_REGAL], [0.5, C.COLOR_REGAL], [0.5, C.COLOR_UNERREICHBAR], [0.75, C.COLOR_UNERREICHBAR],
           [0.75, C.COLOR_BESUCHT], [1.0, C.COLOR_BESUCHT]]


def lock_axes(fig):
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def _base(fig, height=340):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=-0.25), plot_bgcolor="rgba(0,0,0,0)")
    return lock_axes(fig)


def _felder(lab, besucht) -> np.ndarray:
    z = np.where(lab.wand, 1.0, 2.0)
    for r, c in lab.zellen:
        z[r, c] = 0.0
    for s in besucht:
        r, c = lab.zellen[s]
        z[r, c] = 3.0
    return z


def _schriftgroesse(lab) -> int:
    return 26 if lab.zeilen <= 6 else 22 if lab.zeilen <= 8 else 18 if lab.zeilen <= 10 else 15


def build_karte(lab, besuche, aktion, pfeil_farben, unbekannt, spur, hinweis_texte):
    """Karte des Labyrinths. Hintergrund: hellblau = Feld, das der Lerner im Einsatz im Mittel mindestens BESUCH_MARKE-mal je Lauf besucht. Pfeile: häufigste Aktion des Lerners im Einsatz
    (grün wie der Experte, rot anders, grau „?“: der Lerner wählt dort gleichverteilt). Linie: ein Lauf des Lerners (`spur`); der Hover zeigt den Hinweis im Anzeigefeld in jedem Schritt."""
    S = lab.n_zustaende
    xs = [c for _r, c in lab.zellen]
    ys = [r for r, _c in lab.zellen]
    besucht = [s for s in range(S) if besuche[s] >= C.BESUCH_MARKE]
    texte, hover = [], []
    for s in range(S):
        zelle = f"Feld ({ys[s] + 1}, {xs[s] + 1}), erwartete Besuche {besuche[s]:.2f}"
        if s == lab.ziel:
            texte.append("Z")
            hover.append("Ziel (Packstation)")
        elif unbekannt[s]:
            texte.append("?")
            hover.append(zelle + ": wählt gleichverteilt")
        else:
            texte.append(AKTION_PFEILE[int(aktion[s])])
            hover.append(zelle + f": häufigste Aktion {AKTION_NAMEN[int(aktion[s])]}")
    fig = go.Figure()
    fig.add_trace(go.Heatmap(z=_felder(lab, besucht), x=list(range(lab.spalten)), y=list(range(lab.zeilen)), zmin=-0.5, zmax=3.5, colorscale=_FELDER,
                             showscale=False, hoverinfo="skip", xgap=2, ygap=2))
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="text", text=texte, textfont=dict(size=_schriftgroesse(lab), color=pfeil_farben), hovertext=hover, hoverinfo="text", showlegend=False))
    if spur:
        pfad = [spur[0][1]] + [z[4] for z in spur]
        fig.add_trace(go.Scatter(x=[xs[s] for s in pfad], y=[ys[s] for s in pfad], mode="lines+markers", line=dict(color=C.COLOR_SPUR, width=2, dash="dot"), marker=dict(size=5, color=C.COLOR_SPUR),
                                 name="ein Lauf des Lerners", hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=[xs[z[1]] for z in spur], y=[ys[z[1]] for z in spur], mode="markers", marker=dict(size=12, color="rgba(44,90,160,0.01)"), showlegend=False,
                                 hovertext=[f"Schritt {z[0] + 1}: Hinweis {hinweis_texte[i]}, wählt {AKTION_NAMEN[z[3]]}" for i, z in enumerate(spur)], hoverinfo="text"))
    for s, farbe, name in ((lab.start, "#2c5aa0", "Start"), (lab.ziel, "#2F6B65", "Ziel")):
        fig.add_trace(go.Scatter(x=[xs[s]], y=[ys[s]], mode="markers", marker=dict(symbol="square-open", size=40 if lab.zeilen <= 6 else 34 if lab.zeilen <= 10 else 28,
                                 color=farbe, line=dict(width=3)), name=name, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=[-0.5, lab.spalten - 0.5], y=[-0.5, lab.zeilen - 0.5], mode="markers", marker=dict(opacity=0), showlegend=False, hoverinfo="skip"))
    fig.update_layout(height=470, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=-0.05), plot_bgcolor="rgba(0,0,0,0)")
    fig.update_xaxes(showgrid=False, zeroline=False, showticklabels=False, constrain="domain", fixedrange=True)
    fig.update_yaxes(showgrid=False, zeroline=False, showticklabels=False, autorange="reversed", scaleanchor="x", fixedrange=True)
    return fig


def build_streuung(regret0, regret1, titel_x="Regret ohne Hinweis", titel_y="Regret mit Hinweis aus den Demos"):
    """Ein Punkt je Labyrinth: Regret ohne Hinweis (x) gegen Regret mit Hinweis (y); über der Diagonale ist der Hinweis schlechter. Die gestrichelten Linien markieren die Schwelle der Regel."""
    obere = max(max(regret0), max(regret1), 1.0) * 1.05
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, obere], y=[0, obere], mode="lines", line=dict(color="rgba(120,120,120,0.8)", width=1), name="gleich", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=[0, obere], y=[C.SCHWELLE, obere + C.SCHWELLE], mode="lines", line=dict(color="rgba(120,120,120,0.6)", width=1, dash="dash"), name=f"Schwelle {C.SCHWELLE:.1f}".replace(".", ","), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=[0, obere], y=[-C.SCHWELLE, obere - C.SCHWELLE], mode="lines", line=dict(color="rgba(120,120,120,0.6)", width=1, dash="dash"), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=list(regret0), y=list(regret1), mode="markers", marker=dict(color=C.COLOR_PUNKT, size=7), name="ein Labyrinth",
                             hovertemplate="ohne Hinweis %{x:.2f}, mit Hinweis %{y:.2f}<extra></extra>"))
    fig.update_xaxes(title_text=titel_x, range=[-0.02 * obere, obere])
    fig.update_yaxes(title_text=titel_y, range=[-0.02 * obere, obere])
    return _base(fig, 380)


def _log_achse(fig, ns, titel):
    fig.update_xaxes(title_text=titel, type="log", tickvals=list(ns), ticktext=[str(n) for n in ns])


def build_kurven(ns, reihen, markiere=None, titel_x="Läufe des Experten N (logarithmische Achse)"):
    """Regret im Mittel über N für mehrere Bedingungen. `reihen`: Liste (Name, Farbe, Werte je N)."""
    fig = go.Figure()
    for name, farbe, werte in reihen:
        fig.add_trace(go.Scatter(x=list(ns), y=list(werte), mode="lines+markers", name=name, line=dict(color=farbe, width=3), hovertemplate="N = %{x}: Regret %{y:.2f}<extra>" + name + "</extra>"))
    if markiere is not None and markiere in ns:
        fig.add_vline(x=markiere, line_dash="dot", line_color="rgba(120,120,120,0.8)")
    _log_achse(fig, ns, titel_x)
    fig.update_yaxes(title_text="Regret im Mittel", rangemode="tozero")
    return _base(fig)


def build_dagger(ks, reihen):
    """Regret im Mittel über die DAgger-Runden. `reihen`: Liste (Name, Farbe, Werte je Runde)."""
    fig = go.Figure()
    for name, farbe, werte in reihen:
        fig.add_trace(go.Scatter(x=list(ks), y=list(werte), mode="lines+markers", name=name, line=dict(color=farbe, width=3), hovertemplate="Runde %{x}: Regret %{y:.2f}<extra>" + name + "</extra>"))
    fig.update_xaxes(title_text="Runde k von DAgger (ein Lauf des Lerners je Runde)", tickvals=list(ks), ticktext=[str(k) for k in ks])
    fig.update_yaxes(title_text="Regret im Mittel", rangemode="tozero")
    return _base(fig)


def build_balken(namen, werte, farben, etiketten):
    """Balken: Regret im Mittel je Abhilfe; unter jedem Namen die mittlere Zahl der Etiketten."""
    fig = go.Figure()
    fig.add_trace(go.Bar(x=[f"{n}<br>{e:.0f} Etiketten" for n, e in zip(namen, etiketten)], y=list(werte), marker_color=list(farben), hovertemplate="%{y:.2f}<extra></extra>"))
    fig.add_hline(y=B.AUSFALL_SCHWELLE, line_dash="dot", line_color="rgba(120,120,120,0.8)")
    fig.update_xaxes(type="category")
    fig.update_yaxes(title_text="Regret im Mittel", rangemode="tozero")
    return _base(fig, 380)
