"""Läufe des Experten und DAgger (Ross, Gordon und Bagnell 2011, Abschnitt 3) im Labyrinth; derselbe Kern wie in der Demo „DAgger“ (Stück 3), hier ohne den Gang mit Stichgängen.

Gebraucht wird DAgger nur für den Währungsvergleich: Wie viele Läufe des Experten bräuchte Verhaltensklonen für das Datenbudget, das DAgger nach k Runden verbraucht hat?

Ablauf (β = 1 nur im ersten Lauf, danach läuft der Lerner allein): Runde 0 = ein Lauf des Experten; Runde k+1: der Lerner läuft allein, der Experte beschriftet jeden dabei besuchten Zustand,
die Paare kommen zum Datensatz, der Lerner lernt neu. Im Stillstand zählt derselbe Zustand mehrfach."""

from dataclasses import dataclass

import numpy as np

import bewertung as B
import kvv_constants as C
from kvv_rng import SplitMix64
from experte import einhot, experten_politik
from labyrinth import Labyrinth, lauf, neues_labyrinth
from lerner import lerne


@dataclass(frozen=True)
class Instanz:
    """Welt mit ihrem Experten."""
    lab: Labyrinth
    T: int
    aktion: np.ndarray       # a*(s)
    experte: np.ndarray      # einhot-Politik des Experten


def baue_labyrinth(groesse: int, regal: int, seed: int, rutschen: int) -> Instanz:
    lab = neues_labyrinth(groesse, groesse, seed, regal / 100.0, rutschen / 100.0)
    aktion = experten_politik(lab)
    return Instanz(lab, B.horizont(groesse, groesse), aktion, einhot(aktion))


def experten_laeufe(inst: Instanz, seed: int, n: int) -> list:
    """`n` Läufe des Experten, je als Liste von Paaren (Zustand, Aktion); Zufalls-Seed = Seed + Versatz (derselbe Strom wie in den Stücken 1 bis 3)."""
    rng = SplitMix64(seed + C.DEMO_SEED_VERSATZ)
    return [lauf(inst.lab, inst.experte, inst.T, rng) for _ in range(n)]


def _lerner_lauf(inst: Instanz, politik: np.ndarray, rng: SplitMix64) -> list:
    """Zustände, die der Lerner allein auf einem Lauf besucht (ohne das Ziel), in der Reihenfolge der Besuche, höchstens T."""
    lab, s, zustaende = inst.lab, inst.lab.start, []
    for _ in range(inst.T):
        if s == lab.ziel:
            break
        zustaende.append(s)
        a = rng.choice(politik[s])
        s = rng.choice(lab.P[s, a])
    return zustaende


@dataclass(frozen=True)
class Runde:
    k: int
    bew: B.Bewertung              # DAgger nach k Runden
    n_etiketten: int              # Paare in D_k
    n_zustaende: int              # verschiedene Zustände in D_k


def dagger(inst: Instanz, seed: int, art: str, tiefe: int, runden: int, je_runde: int = 1) -> list:
    """Runden 0 bis `runden` einschließlich; Rückgabe: Liste von `Runde` (Bewertung und Größe des Datensatzes)."""
    daten = list(experten_laeufe(inst, seed, 1)[0])
    rng = SplitMix64(seed + C.LAUF_SEED_VERSATZ)
    ausgabe = []
    for k in range(runden + 1):
        politik = lerne(inst.lab, daten, art, tiefe)
        bew = B.bewerte(inst.lab, politik, inst.aktion, inst.experte, inst.T)
        ausgabe.append(Runde(k, bew, len(daten), len({s for s, _a in daten})))
        if k < runden:
            for _ in range(je_runde):
                daten += [(s, int(inst.aktion[s])) for s in _lerner_lauf(inst, politik, rng)]
    return ausgabe
