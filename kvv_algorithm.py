"""Kern: Lerner mit Hinweis im Anzeigefeld, exakte Bewertung im erweiterten Zustandsraum, Eingriffstest, Eingriffe als Abhilfe, DAgger mit Hinweis.

Der Experte handelt stationär nach der **Zelle**; einen Hinweis im Anzeigefeld nutzt er nicht. In seinen Demonstrationen ist der Hinweis aber mit der nächsten Aktion
verknüpft. Zwei Hinweise:

* **letzte Aktion** (am Start „keine“, Wert 4): wer nach Osten gelaufen ist, läuft oft weiter nach Osten (Confounder Z^t = vorherige Aktion, de Haan, Jayaraman und Levine 2019, Abschnitt 3);
* **Schrittzähler** t = Zahl der bisherigen Schritte (eine eigene Erweiterung, in der Arbeit kommt sie nicht vor): ohne Rutschen gehört zu jedem t genau eine Zelle und eine Aktion.

Der Lerner bekommt (Zelle, Hinweis) als Eingabe; im Einsatz zeigt der Hinweis seinen **eigenen** Verlauf. Bedingungen der Trainingsdaten: **K0** ohne Hinweis, **K1** Hinweis wie in den
Demonstrationen des Experten, **K2** Hinweis zufällig im Datensatz (Platzhalter ohne Zusammenhang mit der Aktion). Die Bewertung ist exakt (Zustandsverteilung über Zelle und Hinweis
fortschreiben), zufällig sind nur Labyrinth, Läufe des Experten, Platzhalter-Hinweise, Eingriffe und Lernerläufe."""

import numpy as np

import bewertung as B
import dagger as D
import kvv_constants as C
from kvv_rng import SplitMix64
from lerner import lerne

KEIN = C.KEIN


def n_hinweise(hinweis: int, T: int) -> int:
    """Zahl der Hinweiswerte: 5 bei der letzten Aktion (vier Aktionen und „keine“), T beim Schrittzähler."""
    return 5 if hinweis == C.LETZTE else T


# --- Daten ------------------------------------------------------------------------------------------------------------------------------------

def tripel(laeufe: list, hinweis: int) -> list:
    """(Zelle, Hinweis, Aktion) aus Läufen [(Zelle, Aktion), ...]: Hinweis = Aktion des Vorgängerschritts im selben Lauf (am Start 4) bzw. die Zahl der bisherigen Schritte; 0 ohne Hinweis."""
    aus = []
    for lauf in laeufe:
        letzte = KEIN
        for t, (s, a) in enumerate(lauf):
            aus.append((s, letzte if hinweis == C.LETZTE else t if hinweis == C.ZAEHLER else 0, a))
            letzte = a
    return aus


def platzhalter(trip: list, seed: int, hinweis: int, T: int) -> list:
    """K2: den Hinweis durch einen gleichverteilten zufälligen ersetzen (letzte Aktion: eine der vier Aktionen, das „keine“ am Start bleibt; Schrittzähler: ein Wert 0 .. T-1)."""
    if hinweis == C.LETZTE:
        rng = SplitMix64(seed + C.HINT_SEED_VERSATZ)
        return [(s, l if l == KEIN else rng.below(4), a) for s, l, a in trip]
    rng = SplitMix64(seed + C.UHR_SEED_VERSATZ)
    return [(s, rng.below(T), a) for s, _t, a in trip]


def interventionen(inst, trip: list, seed: int, alle: bool, hinweis: int) -> list:
    """Interventionsabfragen: zu den vom Experten besuchten Zellen der Daten Beispiele mit **gesetztem** Hinweis, Etikett = Expertenaktion der Zelle.
    alle=False („iv1“): je Tripel ein Zusatzbeispiel mit zufälligem Hinweis; alle=True („iv4“): je verschiedener besuchter Zelle alle Hinweiswerte (vier Aktionen bzw. alle Schrittzahlen 0 .. T-1)."""
    rng = SplitMix64(seed + C.IV_SEED_VERSATZ)
    werte = 4 if hinweis == C.LETZTE else inst.T
    if alle:
        zellen = sorted({s for s, _l, _a in trip})
        return [(s, h, int(inst.aktion[s])) for s in zellen for h in range(werte)]
    return [(s, rng.below(werte), int(inst.aktion[s])) for s, _l, _a in trip]


# --- Lerner mit Hinweis ------------------------------------------------------------------------------------------------------------------------

def _gini(y):
    if len(y) == 0:
        return 0.0
    anteil = np.bincount(y, minlength=4) / len(y)
    return float(1.0 - (anteil ** 2).sum())


def baum_k(X, y, tiefe):
    """Wie `lerner.baum_anpassen`, aber mit beliebig vielen Merkmalen (Reihenfolge = Gleichstandsregel: das erste Merkmal, die kleinste Schwelle gewinnt)."""
    def bauen(idx, rest):
        lab = y[idx]
        mehrheit = int(np.argmax(np.bincount(lab, minlength=4)))
        if rest == 0 or _gini(lab) == 0.0:
            return ("blatt", mehrheit)
        beste = None
        for f in range(X.shape[1]):
            for schwelle in np.unique(X[idx, f])[:-1]:
                links = idx[X[idx, f] <= schwelle]
                rechts = idx[X[idx, f] > schwelle]
                punkte = (len(links) * _gini(y[links]) + len(rechts) * _gini(y[rechts])) / len(idx)
                if beste is None or punkte < beste[0] - 1e-12:
                    beste = (punkte, f, float(schwelle), links, rechts)
        if beste is None:
            return ("blatt", mehrheit)
        _, f, schwelle, links, rechts = beste
        return ("knoten", f, schwelle, bauen(links, rest - 1), bauen(rechts, rest - 1))
    return bauen(np.arange(len(y)), tiefe)


def baum_wert(baum, x) -> int:
    k = baum
    while k[0] == "knoten":
        k = k[3] if x[k[1]] <= k[2] else k[4]
    return k[1]


def baum_vorhersagen(baum, X: np.ndarray) -> np.ndarray:
    """Vorhersage des Baums für alle Zeilen von X auf einmal (dieselbe Regel wie `baum_wert`)."""
    aus = np.zeros(len(X), dtype=int)

    def abwaerts(k, idx):
        if len(idx) == 0:
            return
        if k[0] == "blatt":
            aus[idx] = k[1]
            return
        links = X[idx, k[1]] <= k[2]
        abwaerts(k[3], idx[links])
        abwaerts(k[4], idx[~links])

    abwaerts(baum, np.arange(len(X)))
    return aus


def merkmale(lab, s: int, h: int, hinweis: int) -> list:
    """Merkmale des Baums: Zeile, Spalte, dann beim Hinweis „letzte Aktion“ vier Anzeiger (letzte Aktion = Norden/Osten/Süden/Westen, alle null am Start), beim Schrittzähler t."""
    z, sp = lab.xy[s]
    if hinweis == C.LETZTE:
        return [z, sp] + [1.0 if h == a else 0.0 for a in range(4)]
    return [z, sp, float(h)]


def alle_merkmale(lab, hinweis: int, H: int) -> np.ndarray:
    """Die Merkmale `merkmale` aller Eingaben (Zelle s, Hinweis h) als Matrix (S · H, Merkmale), Reihenfolge: Zelle, dann Hinweis."""
    S = lab.n_zustaende
    zeile = np.repeat(lab.xy[:, 0], H)
    spalte = np.repeat(lab.xy[:, 1], H)
    h = np.tile(np.arange(H), S)
    if hinweis == C.LETZTE:
        return np.column_stack([zeile, spalte] + [(h == a).astype(float) for a in range(4)])
    return np.column_stack([zeile, spalte, h.astype(float)])


def lerne_hinweis(lab, trip: list, art: str, tiefe: int, hinweis: int, mit: bool, T: int, w: float = 1.0) -> np.ndarray:
    """Politik (S, H, 4) mit H = `n_hinweise(hinweis, T)`. Ohne Hinweis (`mit=False`): die Politik des gemeinsamen Lerners aus den Paaren (Zelle, Aktion), für jeden Hinweis gleich.
    `w`: Gewicht des Hinweises im Abstand des 1-NN (Manhattan der Zelle + w · [Hinweise verschieden] bei der letzten Aktion, + w · |Δt| beim Schrittzähler).
    Eine nie gesehene Eingabe (Zelle, Hinweis) wählt bei der Tabelle jede Aktion mit 1/4."""
    S = lab.n_zustaende
    H = n_hinweise(hinweis, T)
    if not mit:
        pi = lerne(lab, [(s, a) for s, _h, a in trip], art, tiefe)
        return np.repeat(pi[:, None, :], H, axis=1)
    pi = np.full((S, H, 4), 0.25)
    if not trip:
        return pi
    if art == "Baum":
        X = np.array([merkmale(lab, s, h, hinweis) for s, h, _a in trip])
        y = np.array([a for _s, _h, a in trip])
        baum = baum_k(X, y, tiefe)
        return np.eye(4)[baum_vorhersagen(baum, alle_merkmale(lab, hinweis, H))].reshape(S, H, 4)
    zaehler = np.zeros((S, H, 4))
    for s, h, a in trip:
        zaehler[s, h, a] += 1
    gesehen = zaehler.sum(axis=2) > 0
    pi[gesehen] = np.eye(4)[zaehler[gesehen].argmax(axis=1)]
    if art == "1-NN":
        paare = [(s, h) for s in range(S) for h in range(H) if gesehen[s, h]]
        P = np.array(paare)
        werte = np.arange(H)
        for s in range(S):
            fehlt = werte[~gesehen[s]]
            if len(fehlt) == 0:
                continue
            zelle = np.abs(lab.xy[P[:, 0]] - lab.xy[s]).sum(axis=1)
            unterschied = (P[:, 1][None, :] != fehlt[:, None]) if hinweis == C.LETZTE else np.abs(P[:, 1][None, :] - fehlt[:, None])
            naechster = np.argmin(zelle[None, :] + w * unterschied, axis=1)       # bei Gleichstand das erste Paar (Reihenfolge: Zelle, dann Hinweis)
            for h, k in zip(fehlt, naechster):
                s2, h2 = paare[int(k)]
                pi[s, h] = pi[s2, h2]
    elif art != "Tabelle":
        raise ValueError(art)
    return pi


# --- exakte Bewertung im erweiterten Zustandsraum ----------------------------------------------------------------------------------------------

def verteilungen_hinweis(lab, pi: np.ndarray, T: int, hinweis: int):
    """Die Zustandsverteilungen des Lerners im Einsatz mit seinem eigenen Hinweis.
    Letzte Aktion: d_t (S, 5) über (Zelle, letzte Aktion), t = 0 .. T-1, und die Aktionsgewichte w_t[s, a] = Summe_l d_t[s, l] pi[s, l, a].
    Schrittzähler: d_t (S,) über die Zellen und w_t[s, a] = d_t[s] pi[s, t, a]. Rückgabe: (Liste d_t, Liste w_t)."""
    ds, ws = [], []
    if hinweis == C.LETZTE:
        d = np.zeros((lab.n_zustaende, 5))
        d[lab.start, KEIN] = 1.0
        for _ in range(T):
            w = np.einsum("sl,sla->sa", d, pi)
            ds.append(d)
            ws.append(w)
            nd = np.zeros_like(d)
            nd[:, :4] = np.einsum("sa,sat->ta", w, lab.P)
            d = nd
        return ds, ws
    d = np.zeros(lab.n_zustaende)
    d[lab.start] = 1.0
    for t in range(T):
        w = d[:, None] * pi[:, t, :]
        ds.append(d)
        ws.append(w)
        d = np.einsum("sa,sat->t", w, lab.P)
    return ds, ws


def rueckgabe_hinweis(lab, pi: np.ndarray, T: int, hinweis: int) -> float:
    return float(sum((w * lab.R).sum() for w in verteilungen_hinweis(lab, pi, T, hinweis)[1]))


def politik_do(pi: np.ndarray, hinweis: int) -> np.ndarray:
    """Politik unter dem Eingriff „Hinweis bei jedem Schritt unabhängig zufällig setzen“: Mittel über die Hinweiswerte (bei der letzten Aktion die vier Aktionen, ohne das „keine“;
    beim Schrittzähler alle Schrittzahlen 0 .. T-1). Eine gewöhnliche Markow-Politik auf der Zelle."""
    return pi[:, :4, :].mean(axis=1) if hinweis == C.LETZTE else pi.mean(axis=1)


def empfindlichkeit(lab, pi: np.ndarray, inst, hinweis: int) -> float:
    """Anteil der Besuche des Experten (vor dem Ziel) in Zellen, in denen die Politik des Lerners vom Hinweis abhängt (bei der letzten Aktion von den vier Aktionen, ohne das „keine“)."""
    bes = B.vor_dem_ziel(lab, inst.experte, inst.T)
    if hinweis == C.LETZTE:
        abh = np.array([max(0.5 * np.abs(pi[s, l1] - pi[s, l2]).sum() for l1 in range(4) for l2 in range(4)) > 1e-9 for s in range(lab.n_zustaende)])
    else:
        abh = np.abs(pi - pi[:, :1, :]).sum(axis=2).max(axis=1) > 1e-9
    return float(bes[abh].sum() / bes.sum())


def auswerten(inst, pi: np.ndarray, hinweis: int) -> dict:
    """Regret mit dem natürlichen Hinweis (der Lerner sieht seinen eigenen Verlauf), Regret unter dem Eingriffstest (Hinweis bei jedem Schritt zufällig), Empfindlichkeit, Ausfall.
    `pi` aus `lerne_hinweis` (auch ohne Hinweis: dann ist der Hinweis ohne Wirkung und beide Regrets stimmen überein)."""
    lab, T = inst.lab, inst.T
    j_e = B.rueckgabe(lab, inst.experte, T)
    regret = float(j_e - rueckgabe_hinweis(lab, pi, T, hinweis))
    regret_do = float(j_e - B.rueckgabe(lab, politik_do(pi, hinweis), T))
    return {"regret": regret, "regret_do": regret_do, "emp": empfindlichkeit(lab, pi, inst, hinweis), "ausfall": regret > B.AUSFALL_SCHWELLE}


def trefferquote_daten(trip: list, pi: np.ndarray) -> float:
    """Mittlere Wahrscheinlichkeit, mit der die Politik die Aktion des Tripels wählt (in nie gesehenen Eingaben 1/4)."""
    return float(np.mean([pi[s, h, a] for s, h, a in trip]))


# --- Lauf des Lerners im Einsatz ------------------------------------------------------------------------------------------------------------------

def lerner_spur(inst, pi: np.ndarray, hinweis: int, seed: int) -> list:
    """Ein Lauf des Lerners allein (SplitMix64, Zufalls-Seed + doppelter Versatz): Liste (t, Zelle, Hinweis, gewählte Aktion, Zelle danach), höchstens T Schritte, bis zum Ziel."""
    lab, rng = inst.lab, SplitMix64(seed + C.LAUF_SEED_VERSATZ)
    s, letzte, spur = lab.start, KEIN, []
    for t in range(inst.T):
        if s == lab.ziel:
            break
        h = letzte if hinweis == C.LETZTE else t
        a = rng.choice(pi[s, h])
        s2 = rng.choice(lab.P[s, a])
        spur.append((t, s, h, a, s2))
        s, letzte = s2, a
    return spur


# --- DAgger mit Hinweis ---------------------------------------------------------------------------------------------------------------------------

def dagger_hinweis(inst, seed: int, art: str, tiefe: int, runden: int, hinweis: int, mit: bool, w: float = 1.0) -> list:
    """Wie `dagger.dagger` (Runde 0 = ein Lauf des Experten, danach läuft der Lerner allein, ein Lauf je Runde), aber der Lerner läuft mit seinem eigenen Hinweis; das Etikett ist die
    Expertenaktion der Zelle. Rückgabe: Liste (k, auswerten-Ergebnis, Zahl der Etiketten) für k = 0 .. runden."""
    lab = inst.lab
    trip = tripel([D.experten_laeufe(inst, seed, 1)[0]], hinweis)
    rng = SplitMix64(seed + C.LAUF_SEED_VERSATZ)
    aus = []
    for k in range(runden + 1):
        pi = lerne_hinweis(lab, trip, art, tiefe, hinweis, mit, inst.T, w)
        aus.append((k, auswerten(inst, pi, hinweis), len(trip)))
        if k < runden:
            s, letzte = lab.start, KEIN
            for t in range(inst.T):
                if s == lab.ziel:
                    break
                h = letzte if hinweis == C.LETZTE else t
                trip.append((s, h, int(inst.aktion[s])))
                a = rng.choice(pi[s, h])
                s = rng.choice(lab.P[s, a])
                letzte = a
    return aus


# --- Messreihen über feste Labyrinthe ---------------------------------------------------------------------------------------------------------------

def feste_welt(groesse: int, regal: int, rutschen: int, seeds=C.SWEEP_SEEDS, n_max: int = C.N_MAX) -> list:
    """Je Zufalls-Seed (Seed, Instanz, die ersten `n_max` Läufe des Experten); ein kleineres N nimmt die ersten Läufe (die Datensätze wachsen ineinander)."""
    ausgabe = []
    for seed in seeds:
        inst = D.baue_labyrinth(groesse, regal, seed, rutschen)
        ausgabe.append((seed, inst, D.experten_laeufe(inst, seed, n_max)))
    return ausgabe


def daten_der_bedingung(inst, laeufe: list, seed: int, hinweis: int, kond: str) -> list:
    """Trainingsdaten (Tripel) der Bedingung K0 (ohne Hinweis), K1 (Hinweis wie in den Demos) oder K2 (Hinweis zufällig)."""
    trip = tripel(laeufe, hinweis)
    return platzhalter(trip, seed, hinweis, inst.T) if kond == "K2" else trip


def messe(welt: list, art: str, tiefe: int, hinweis: int, n: int, kond: str, w: float = 1.0, extra: str | None = None) -> list:
    """Je Labyrinth das Ergebnis von `auswerten` (dazu `etiketten` und `treffer_daten`) für die Bedingung `kond` mit den ersten n Läufen des Experten.
    `extra`: None | "iv1" | "iv4": Eingriffsabfragen zu den Daten von K1 (nur sinnvoll mit kond = "K1")."""
    h = hinweis if hinweis != C.OHNE else C.LETZTE
    ausgabe = []
    for seed, inst, laeufe in welt:
        trip = daten_der_bedingung(inst, laeufe[:n], seed, h, kond)
        if extra:
            trip = trip + interventionen(inst, trip, seed, extra == "iv4", h)
        pi = lerne_hinweis(inst.lab, trip, art, tiefe, h, kond != "K0", inst.T, w)
        r = auswerten(inst, pi, h)
        r["etiketten"] = len(trip)
        r["treffer_daten"] = trefferquote_daten(trip, pi)
        ausgabe.append(r)
    return ausgabe


def messe_frisch(welt: list, art: str, tiefe: int, hinweis: int, n: int, kond: str, w: float = 1.0) -> list:
    """Je Labyrinth: Trefferquote der Politik auf den eigenen Trainingsdaten und auf frischen Läufen des Experten (anderer Zufalls-Seed, mit dem natürlichen Hinweis)."""
    ausgabe = []
    for seed, inst, laeufe in welt:
        trip = daten_der_bedingung(inst, laeufe[:n], seed, hinweis, kond)
        pi = lerne_hinweis(inst.lab, trip, art, tiefe, hinweis, kond != "K0", inst.T, w)
        frisch = tripel(D.experten_laeufe(inst, seed + C.FRISCH_SEED_VERSATZ, C.N_FRISCH), hinweis)
        ausgabe.append({"training": trefferquote_daten(trip, pi), "frisch": trefferquote_daten(frisch, pi), "regret": auswerten(inst, pi, hinweis)["regret"]})
    return ausgabe


def messe_dagger(welt: list, art: str, tiefe: int, hinweis: int, mit: bool, runden: int = max(C.RUNDEN), w: float = 1.0) -> list:
    """Je Labyrinth die Liste (k, Ergebnis, Etiketten) von `dagger_hinweis` für k = 0 .. runden."""
    return [dagger_hinweis(inst, seed, art, tiefe, runden, hinweis, mit, w) for seed, inst, _laeufe in welt]


def vergleich(r0: list, r1: list, schwelle: float = C.SCHWELLE) -> tuple:
    """Je Labyrinth: in wie vielen ist r1 um mehr als `schwelle` Regret schlechter, besser, innerhalb der Schwelle gleich."""
    d = np.array([y["regret"] - x["regret"] for x, y in zip(r0, r1)])
    return int((d > schwelle).sum()), int((d < -schwelle).sum()), int((np.abs(d) <= schwelle).sum())


def mittel(r: list, schluessel: str = "regret") -> float:
    return float(np.mean([x[schluessel] for x in r]))
