"""Kennzahlen, Verdikt-Logik und Messreihen der Demo „Kausale Verwechslung: Wann schadet ein Hinweis?“. Jedes Verdikt ist eine reine Funktion (Art, Text)."""

from dataclasses import dataclass

import numpy as np

import bewertung as B
import dagger as D
import kvv_algorithm as A
import kvv_constants as C
from labyrinth import AKTION_NAMEN, AKTION_PFEILE


@dataclass(frozen=True)
class Settings:
    groesse: int = C.DEFAULT_GROESSE
    regal: int = C.DEFAULT_REGAL            # Prozent
    seed: int = C.DEFAULT_SEED
    rutschen: int = C.DEFAULT_RUTSCHEN      # Prozent
    n: int = C.DEFAULT_N
    lerner: int = C.DEFAULT_LERNER
    hinweis: int = C.DEFAULT_HINWEIS
    gewicht: int = C.DEFAULT_GEWICHT        # Index in C.GEWICHTE

    @property
    def art(self) -> str:
        return C.LERNER_ARTEN[self.lerner][0]

    @property
    def tiefe(self) -> int:
        return C.LERNER_ARTEN[self.lerner][1]

    @property
    def lerner_name(self) -> str:
        return C.LERNER_NAMEN[self.lerner]

    @property
    def hinweis_name(self) -> str:
        return C.HINWEIS_NAMEN[self.hinweis]

    @property
    def w(self) -> float:
        return C.GEWICHTE[self.gewicht]


@dataclass(frozen=True)
class Analyse:
    inst: D.Instanz
    laeufe: list                  # die ersten N Läufe des Experten
    pi0: np.ndarray               # Politik ohne Hinweis (S, H, 4)
    pi1: np.ndarray               # Politik mit Hinweis wie in den Demos (bei „ohne Hinweis“ gleich pi0)
    r0: dict                      # auswerten-Ergebnis K0
    r1: dict                      # auswerten-Ergebnis K1
    etiketten: int                # beschriftete Beispiele
    gewaehlt: np.ndarray          # je Zelle die am häufigsten gewählte Aktion des Lerners im Einsatz (bei nie besuchten Zellen: nach dem Mittel über die Hinweise)
    unbekannt: np.ndarray         # bool je Zelle: der Lerner wählt dort gleichverteilt
    besuche: np.ndarray           # erwartete Besuche je Zelle vor dem Ziel im Einsatz
    spur: list                    # ein Lauf des Lerners: (t, Zelle, Hinweis, Aktion, Zelle danach)


def analysiere(settings: Settings) -> Analyse:
    inst = D.baue_labyrinth(settings.groesse, settings.regal, settings.seed, settings.rutschen)
    lab, T = inst.lab, inst.T
    h = settings.hinweis if settings.hinweis != C.OHNE else C.LETZTE
    laeufe = D.experten_laeufe(inst, settings.seed, settings.n)
    trip = A.tripel(laeufe, h)
    pi0 = A.lerne_hinweis(lab, trip, settings.art, settings.tiefe, h, False, T, settings.w)
    pi1 = pi0 if settings.hinweis == C.OHNE else A.lerne_hinweis(lab, trip, settings.art, settings.tiefe, h, True, T, settings.w)
    r0 = A.auswerten(inst, pi0, h)
    r1 = r0 if settings.hinweis == C.OHNE else A.auswerten(inst, pi1, h)
    _ds, ws = A.verteilungen_hinweis(lab, pi1, T, h)
    wsum = np.sum(ws, axis=0)
    besuche = wsum.sum(axis=1)
    besuche[lab.ziel] = 0.0
    waehle = wsum / np.maximum(wsum.sum(axis=1, keepdims=True), 1e-300)
    ohne_besuch = wsum.sum(axis=1) < 1e-12
    waehle[ohne_besuch] = A.politik_do(pi1, h)[ohne_besuch]
    unbekannt = np.all(np.isclose(waehle, 0.25), axis=1)
    unbekannt[lab.ziel] = False
    return Analyse(inst, laeufe, pi0, pi1, r0, r1, len(trip), waehle.argmax(axis=1), unbekannt, besuche, A.lerner_spur(inst, pi1, h, settings.seed))


def spur_zeilen(a: Analyse, hinweis: int, maximal: int = C.SPUR_ZEILEN) -> list:
    """Die ersten Schritte der Spur als Tabellenzeilen: Hinweis im Anzeigefeld, Aktion des Lerners, Aktion des Experten."""
    lab = a.inst.lab
    zeilen = []
    for t, s, h, akt, _s2 in a.spur[:maximal]:
        zeilen.append({"Schritt": t + 1, "Feld (Zeile, Spalte)": f"({lab.zellen[s][0] + 1}, {lab.zellen[s][1] + 1})", "Hinweis im Anzeigefeld": hinweis_text(h, hinweis),
                       "Aktion des Lerners": AKTION_NAMEN[akt], "Aktion des Experten": AKTION_NAMEN[int(a.inst.aktion[s])], "gleich": "ja" if akt == int(a.inst.aktion[s]) else "nein"})
    return zeilen


def hinweis_text(h: int, hinweis: int) -> str:
    """Anzeige des Hinweises: bei der letzten Aktion der Pfeil (am Start „keine“), beim Schrittzähler die Zahl der bisherigen Schritte."""
    if hinweis == C.ZAEHLER:
        return str(h)
    return "keine" if h == C.KEIN else AKTION_PFEILE[h] + " " + AKTION_NAMEN[h]


# --- Messreihen über feste Labyrinthe ---------------------------------------------------------------------------------------------------------

def urteil(r0: list, r1: list) -> dict:
    """Die feste Regel (vorab festgelegt): K1 (Hinweis in den Demos) gegen K0 (ohne Hinweis), Mittel über die Labyrinthe.
    „schadet“: Regret im Mittel um mehr als SCHWELLE größer UND in mindestens MIN_LABYRINTHE Labyrinthen um mehr als SCHWELLE größer; „hilft“ entsprechend umgekehrt; sonst „kein“.
    `nur`: bei „kein“ mit einem Mittelwertunterschied über der Schwelle die Zahl der Labyrinthe, die ihn tragen (sonst None)."""
    d = A.mittel(r1) - A.mittel(r0)
    schlechter, besser, gleich = A.vergleich(r0, r1)
    if d > C.SCHWELLE and schlechter >= C.MIN_LABYRINTHE:
        art, nur = "schadet", None
    elif d < -C.SCHWELLE and besser >= C.MIN_LABYRINTHE:
        art, nur = "hilft", None
    else:
        art = "kein"
        nur = (schlechter if d > 0 else besser) if abs(d) > C.SCHWELLE else None
    return {"art": art, "nur": nur, "differenz": d, "schlechter": schlechter, "besser": besser, "gleich": gleich}


def abhilfen_zeilen(n: int, r0: list, r1: list, kurve: dict, d0: list, d1: list, iv1: list, iv4: list) -> list:
    """Die Zeilen der Tabelle „Abhilfen“: Regret im Mittel, Ausfälle, Etiketten im Mittel, der Vergleich ohne Hinweis auf demselben Weg und der Abstand dazu (Regret minus Vergleich).
    `kurve`: {N: (K0, K1, K2)} für N in C.NS (hier nur N = 55 gebraucht), `d0`/`d1`: DAgger ohne bzw. mit Hinweis je Labyrinth (Liste (k, Ergebnis, Etiketten)), `iv1`/`iv4`: K1 mit Eingriffsabfragen."""
    letzte = max(C.RUNDEN)
    k0n = A.mittel(r0)
    gross = max(C.NS)

    def zeile(name, farbe, r, referenz):
        regret = A.mittel(r)
        return {"name": name, "farbe": farbe, "regret": regret, "ausfall": sum(x["ausfall"] for x in r), "etiketten": A.mittel(r, "etiketten"), "referenz": referenz, "abstand": regret - referenz}

    dagger1 = [{"regret": x[letzte][1]["regret"], "ausfall": x[letzte][1]["ausfall"], "etiketten": x[letzte][2]} for x in d1]
    dagger0 = A.mittel([{"regret": x[letzte][1]["regret"]} for x in d0])
    return [zeile("Hinweis weglassen (K0)", C.COLOR_K0, r0, k0n),
            zeile("Verhaltensklonen mit Hinweis (K1)", C.COLOR_K1, r1, k0n),
            zeile(f"Mehr Läufe (N = {gross})", C.COLOR_K1, kurve[gross][1], A.mittel(kurve[gross][0])),
            zeile(f"DAgger, {letzte} Runden", C.COLOR_IV, dagger1, dagger0),
            zeile("Eingriff iv1", C.COLOR_IV, iv1, k0n),
            zeile("Eingriff iv4", C.COLOR_IV, iv4, k0n)]


def verdict_treffer(s: Settings, f0: list, f1: list) -> tuple:
    """Verdikt zur Trefferquote: zeigt sich der Hinweis im Training, oder erst auf frischen Demonstrationen? `f0`/`f1`: je Labyrinth {training, frisch, regret} für K0 bzw. K1."""
    t0, t1 = A.mittel(f0, "training"), A.mittel(f1, "training")
    v0, v1 = A.mittel(f0, "frisch"), A.mittel(f1, "frisch")
    zahlen = f"Trainingsdaten {zahl(t0, 4)} ohne gegen {zahl(t1, 4)} mit Hinweis, frische Demonstrationen {zahl(v0, 4)} ohne gegen {zahl(v1, 4)} mit Hinweis. "
    ohne_rutschen = " Ohne Rutschen läuft der Experte jedes Mal denselben Weg: Frische Demonstrationen sind dann dieselben Beispiele wie im Training." if s.rutschen == 0 else ""
    if abs(t1 - t0) <= C.TREFFER_SCHWELLE and v0 - v1 > C.TREFFER_SCHWELLE:
        return "warning", zahlen + f"Auf den Trainingsdaten unterscheiden sich beide um höchstens {zahl(C.TREFFER_SCHWELLE)}, auf frischen Demonstrationen um mehr: Der Unterschied zeigt sich erst an Daten, die der Lerner nicht gelernt hat." + ohne_rutschen
    if v1 - v0 > C.TREFFER_SCHWELLE:
        return "success", zahlen + f"Auf frischen Demonstrationen liegt die Trefferquote mit Hinweis um mehr als {zahl(C.TREFFER_SCHWELLE)} höher." + ohne_rutschen
    if v0 - v1 > C.TREFFER_SCHWELLE:
        return "warning", zahlen + f"Auf frischen Demonstrationen liegt die Trefferquote mit Hinweis um mehr als {zahl(C.TREFFER_SCHWELLE)} niedriger; schon auf den Trainingsdaten unterscheiden sich beide um mehr als {zahl(C.TREFFER_SCHWELLE)}." + ohne_rutschen
    return "info", zahlen + f"Auf frischen Demonstrationen unterscheiden sich beide um höchstens {zahl(C.TREFFER_SCHWELLE)}: Unter dieser Schwelle (eine Wahl dieser Demo) gilt kein Unterschied." + ohne_rutschen


# --- Anzeige ----------------------------------------------------------------------------------------------------------------------------------

def zahl(x: float, stellen: int = 2) -> str:
    return f"{x:.{stellen}f}".replace(".", ",")


def prozent(x: float) -> str:
    return f"{100 * x:.1f} %".replace(".", ",")


def laeufe_text(n: int) -> str:
    return f"{n} {'Lauf' if n == 1 else 'Läufe'} des Experten"


def laeufe_dativ(n: int) -> str:
    return f"{n} {'Lauf' if n == 1 else 'Läufen'} des Experten"


def reihe_text(zeilen: list, ns=C.NS) -> str:
    """Regret je N, z. B. „11,16 → 5,08 → 3,00“. `zeilen`: Wörterbuch {N: Regret}."""
    return " → ".join(zahl(zeilen[n]) for n in ns if n in zeilen)


# --- Verdikte (reine Funktionen: (Art, Text)) -----------------------------------------------------------------------------------------------

def verdict_einzeln(s: Settings, r0: dict, r1: dict) -> tuple:
    """Verdikt für ein einzelnes Labyrinth (keine Messung: ein Labyrinth schwankt stark)."""
    kopf = f"{s.lerner_name}, {laeufe_text(s.n)}: "
    if s.hinweis == C.OHNE:
        return "info", kopf + f"Ohne Hinweis lernt der Lerner nur aus Feld und Aktion; Regret {zahl(r0['regret'])}. Wähle einen Hinweis, um zu sehen, was er ändert."
    d = r1["regret"] - r0["regret"]
    text = kopf + f"Regret {zahl(r1['regret'])} mit dem Hinweis „{s.hinweis_name}“, {zahl(r0['regret'])} ohne Hinweis. "
    do_luecke = r1["regret_do"] - r1["regret"]
    if d > C.SCHWELLE:
        art, text = "warning", text + f"In diesem Labyrinth ist der Regret mit Hinweis um {zahl(d)} größer (Schwelle {zahl(C.SCHWELLE, 1)}). "
    elif d < -C.SCHWELLE:
        art, text = "success", text + f"In diesem Labyrinth ist der Regret mit Hinweis um {zahl(-d)} kleiner (Schwelle {zahl(C.SCHWELLE, 1)}). "
    else:
        art, text = "info", text + f"In diesem Labyrinth liegt der Unterschied innerhalb der Schwelle von {zahl(C.SCHWELLE, 1)}. "
    if do_luecke > C.SCHWELLE:
        text += (f"Im Eingriffstest (Hinweis bei jedem Schritt zufällig gesetzt) ist der Regret {zahl(r1['regret_do'])} statt {zahl(r1['regret'])} im Einsatz mit dem eigenen Verlauf: "
                 f"Auf manchen Feldern wählt der Lerner je nach Hinweis anders (Empfindlichkeit {prozent(r1['emp'])}, gemessen an den Besuchen des Experten). ")
    return art, text + "Ein einzelnes Labyrinth ist keine Messung; entscheidend ist das Experiment über 40 Labyrinthe weiter unten."


def verdict_experiment(s: Settings, r0: list, r1: list, r2: list) -> tuple:
    """Verdikt über die Labyrinthe: die feste Regel `urteil`, mit den Zählungen, und der Eingriffstest."""
    n_lab = len(r0)
    if s.hinweis == C.OHNE:
        return "info", f"Ohne Hinweis gibt es hier nichts zu vergleichen: {s.lerner_name} erreicht über {n_lab} Labyrinthe im Mittel einen Regret von {zahl(A.mittel(r0))} ({laeufe_text(s.n)}). Wähle einen Hinweis."
    u = urteil(r0, r1)
    m0, m1, m2 = A.mittel(r0), A.mittel(r1), A.mittel(r2)
    kopf = (f"{s.lerner_name}, Hinweis „{s.hinweis_name}“, Rutschen {s.rutschen} %, {laeufe_text(s.n)}, {n_lab} Labyrinthe: Regret im Mittel {zahl(m0)} ohne Hinweis, {zahl(m1)} mit dem Hinweis aus den Demos, "
            f"{zahl(m2)} mit zufälligem Hinweis im Datensatz (Platzhalter). Mit dem Hinweis ist der Regret in {u['schlechter']} Labyrinthen um mehr als {zahl(C.SCHWELLE, 1)} größer, in {u['besser']} kleiner, "
            f"in {u['gleich']} innerhalb der Schwelle. ")
    do1, e1 = A.mittel(r1, "regret_do"), A.mittel(r1, "emp")
    eingriff = f"Im Eingriffstest (Hinweis bei jedem Schritt zufällig gesetzt) ist der Regret {zahl(do1)} bei einer Empfindlichkeit von {zahl(e1)}. "
    if u["art"] == "schadet":
        return "warning", kopf + (f"**Schadet** nach der festen Regel (im Mittel um mehr als {zahl(C.SCHWELLE, 1)} schlechter und in mindestens {C.MIN_LABYRINTHE} von {n_lab} Labyrinthen): "
                                  "Eine Deutung: Der Lerner liest den Hinweis als Teil des Zustands, und im Einsatz weicht sein eigener Verlauf von dem der Demonstrationen ab. ") + eingriff
    if u["art"] == "hilft":
        return "success", kopf + (f"**Hilft** nach der festen Regel (im Mittel um mehr als {zahl(C.SCHWELLE, 1)} besser und in mindestens {C.MIN_LABYRINTHE} von {n_lab} Labyrinthen). ") + eingriff
    text = kopf + f"**Kein klarer Effekt** nach der festen Regel (schadet: mindestens {C.MIN_LABYRINTHE} von {n_lab} Labyrinthen um mehr als {zahl(C.SCHWELLE, 1)} schlechter und im Mittel um mehr als {zahl(C.SCHWELLE, 1)}; hilft entsprechend umgekehrt). "
    if u["nur"] is not None:
        text += (f"Im Mittel unterscheiden sich die Regrets um {zahl(abs(u['differenz']))}, aber nur {u['nur']} Labyrinthe tragen den Unterschied (mehr als {zahl(C.SCHWELLE, 1)}): "
                 f"Der Hinweis {'schadet' if u['differenz'] > 0 else 'hilft'} hier nur in diesen Labyrinthen, nicht in den mindestens {C.MIN_LABYRINTHE} von {n_lab}, die die Regel verlangt. ")
    if do1 - m0 > C.SCHWELLE:
        text += eingriff + "Auf manchen Feldern wählt der Lerner also je nach Hinweis anders; der Einsatz mit seinem eigenen Verlauf zeigt es in dieser Einstellung nicht."
    else:
        text += eingriff
    return "info", text.rstrip()


def verdict_abhilfen(zeilen: list) -> tuple:
    """Verdikt für die Tabelle der Abhilfen: `zeilen` mit Abstand zur Vergleichsbedingung ohne Hinweis (die erste Zeile, „Hinweis weglassen“, ist der Vergleich selbst und zählt nicht).
    Welche Abhilfen liegen im Regret höchstens SCHWELLE über ihrem Vergleich?"""
    rest = zeilen[1:]
    nah = [z["name"] for z in rest if z["abstand"] <= C.SCHWELLE]
    fern = [z["name"] for z in rest if z["abstand"] > C.SCHWELLE]
    schwelle = zahl(C.SCHWELLE, 1)
    if not fern:
        return "success", f"Alle gezeigten Abhilfen liegen im Regret höchstens {schwelle} über ihrem Vergleich ohne Hinweis: " + ", ".join(nah) + "."
    if not nah:
        return "warning", f"Keine der gezeigten Abhilfen liegt höchstens {schwelle} über ihrem Vergleich ohne Hinweis: " + ", ".join(fern) + "."
    return "info", f"Höchstens {schwelle} über ihrem Vergleich ohne Hinweis liegen: " + ", ".join(nah) + ". Darüber liegen: " + ", ".join(fern) + "."
