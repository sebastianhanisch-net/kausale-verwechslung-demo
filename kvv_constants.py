"""Konstanten: Regler-Grenzen, feste Annahmen, Farben und Presets."""

GROESSE_MIN, GROESSE_MAX, DEFAULT_GROESSE = 4, 12, 10        # Kantenlänge des quadratischen Rasters
REGAL_MIN, REGAL_MAX, DEFAULT_REGAL = 10, 35, 22              # Wahrscheinlichkeit je Feld, ein Regal zu sein, in Prozent
SEED_MAX, DEFAULT_SEED = 999999, 55                           # Zufalls-Seed des gezeigten Labyrinths
RUTSCHEN_MIN, RUTSCHEN_MAX, DEFAULT_RUTSCHEN = 0, 20, 10     # Rutschwahrscheinlichkeit p in Prozent; Standard mit Rutschen: ohne sie bleibt der Schaden unsichtbar
N_MIN, N_MAX, DEFAULT_N = 1, 55, 3                            # Läufe des Experten, aus denen der Lerner lernt

# Hinweis im Anzeigefeld des Roboters (als Index, damit der Permalink eine Zahl ist)
HINWEIS_MIN, HINWEIS_MAX, DEFAULT_HINWEIS = 0, 2, 1
OHNE, LETZTE, ZAEHLER = 0, 1, 2
HINWEIS_NAMEN = ("ohne Hinweis", "letzte Aktion", "Schrittzähler")
KEIN = 4                                                      # Hinweis „noch keine Aktion“ (nur am Start; nur bei der letzten Aktion)

# Lerner als Index: 0 Tabelle, 1 1-NN, 2 bis 4 Baum der Tiefe 3, 5, 8
LERNER_MIN, LERNER_MAX, DEFAULT_LERNER = 0, 4, 0
LERNER_NAMEN = ("Tabelle", "1-NN", "Baum, Tiefe 3", "Baum, Tiefe 5", "Baum, Tiefe 8")
LERNER_ARTEN = (("Tabelle", 0), ("1-NN", 0), ("Baum", 3), ("Baum", 5), ("Baum", 8))

# Gewicht des Hinweises im Abstand des 1-NN (Abstand = Manhattan der Zelle + Gewicht · Unterschied der Hinweise)
GEWICHTE = (0.1, 0.5, 1.0, 3.0, 10.0)
GEWICHT_MIN, GEWICHT_MAX, DEFAULT_GEWICHT = 0, len(GEWICHTE) - 1, 2

NS = (1, 3, 8, 21, 55)                                        # Läufe des Experten in den Kurven über N
RUNDEN = (0, 1, 2, 5, 10)                                     # DAgger-Runden der Abhilfen
SWEEP_SEEDS = tuple(range(100000, 100040))                    # feste Labyrinthe aller Messreihen: nie ein einzelner Seed als Befund
DEMO_SEED_VERSATZ = 1_000_000                                 # die Läufe des Experten ziehen aus Zufalls-Seed + Versatz (derselbe Strom wie in den Stücken 1 bis 4)
LAUF_SEED_VERSATZ = 2_000_000                                 # die Läufe des Lerners (DAgger, Spur auf der Karte) ziehen aus Zufalls-Seed + doppeltem Versatz
HINT_SEED_VERSATZ = 3_000_000                                 # zufälliger Hinweis im Datensatz (Platzhalter), Hinweis letzte Aktion
IV_SEED_VERSATZ = 4_000_000                                   # Eingriffe: zufällig gesetzte Hinweise
UHR_SEED_VERSATZ = 5_000_000                                  # zufälliger Hinweis im Datensatz (Platzhalter), Schrittzähler
FRISCH_SEED_VERSATZ = 77_777                                  # frische Läufe des Experten für die Trefferquote auf nicht gelernten Daten (Zufalls-Seed + Versatz)
N_FRISCH = 3                                                  # so viele frische Läufe des Experten

# Verdiktregel „schadet / hilft / kein klarer Effekt“ (vorab festgelegt, Vergleich mit Hinweis in den Demos gegen ohne Hinweis, Mittel über die 40 Labyrinthe):
# „schadet“: der Regret im Mittel ist um mehr als SCHWELLE größer UND in mindestens MIN_LABYRINTHE Labyrinthen um mehr als SCHWELLE größer; „hilft“ entsprechend umgekehrt.
SCHWELLE = 1.0
MIN_LABYRINTHE = 30

TREFFER_SCHWELLE = 0.05                                       # Verdikt zur Trefferquote: ein Unterschied der Trefferquote über dieser Schwelle gilt als Unterschied
BESUCH_MARKE = 0.1                                            # Karte: Felder, die der Lerner im Einsatz im Mittel mindestens so oft je Lauf besucht, zählen für die Darstellung als besucht
SPUR_ZEILEN = 12                                              # so viele Schritte der Spur zeigt die Tabelle

COLOR_RICHTIG = "#2F6B65"
COLOR_FALSCH = "#C0392B"
COLOR_UNBEKANNT = "#8a8a8a"
COLOR_K0 = "#4c78a8"                                          # ohne Hinweis
COLOR_K1 = "#C0392B"                                          # Hinweis wie in den Demos
COLOR_K2 = "#E67E22"                                          # Hinweis zufällig im Datensatz (Platzhalter)
COLOR_IV = "#2F6B65"
COLOR_PUNKT = "rgba(192,57,43,0.55)"
COLOR_REGAL = "#8d6e63"
COLOR_FREI = "#f4f1ea"
COLOR_UNERREICHBAR = "#cfcfcf"
COLOR_BESUCHT = "#d6e6f5"                                     # Feld, das der Lerner im Einsatz besucht
COLOR_SPUR = "#2c5aa0"

PRESETS = {
    "Standardfall: Tabelle, letzte Aktion, mit Rutschen": {
        "groesse": DEFAULT_GROESSE, "regal": DEFAULT_REGAL, "seed": DEFAULT_SEED, "rutschen": 10, "n": 3, "lerner": 0, "hinweis": LETZTE, "gewicht": DEFAULT_GEWICHT,
    },
    "Schaden unsichtbar: ohne Rutschen": {
        "groesse": DEFAULT_GROESSE, "regal": DEFAULT_REGAL, "seed": DEFAULT_SEED, "rutschen": 0, "n": 3, "lerner": 0, "hinweis": LETZTE, "gewicht": DEFAULT_GEWICHT,
    },
    "Schrittzähler: klarer Schaden": {
        "groesse": DEFAULT_GROESSE, "regal": DEFAULT_REGAL, "seed": DEFAULT_SEED, "rutschen": 10, "n": 3, "lerner": 0, "hinweis": ZAEHLER, "gewicht": DEFAULT_GEWICHT,
    },
    "Bäume: kein klarer Effekt": {
        "groesse": DEFAULT_GROESSE, "regal": DEFAULT_REGAL, "seed": DEFAULT_SEED, "rutschen": 10, "n": 8, "lerner": 3, "hinweis": LETZTE, "gewicht": DEFAULT_GEWICHT,
    },
    "1-NN: Gewicht des Hinweises": {
        "groesse": DEFAULT_GROESSE, "regal": DEFAULT_REGAL, "seed": DEFAULT_SEED, "rutschen": 10, "n": 3, "lerner": 1, "hinweis": ZAEHLER, "gewicht": DEFAULT_GEWICHT,
    },
}
PRESET_HELP = {
    "Standardfall: Tabelle, letzte Aktion, mit Rutschen": "Eine Tabelle lernt aus drei Läufen des Experten, im Anzeigefeld steht seine letzte Aktion; im Einsatz rutscht der Roboter mit 10 %.",
    "Schaden unsichtbar: ohne Rutschen": "Dieselbe Tabelle ohne Rutschen: Der Roboter bleibt im Gleichschritt, sein Regret ist mit und ohne Hinweis gleich. Der Eingriffstest (Hinweis zufällig setzen) zeigt trotzdem, dass die Tabelle dem Hinweis folgt.",
    "Schrittzähler: klarer Schaden": "Der Schrittzähler (Zahl der bisherigen Schritte) als Hinweis: Ohne Rutschen gehört in den Demonstrationen zu jeder Schrittzahl genau ein Feld mit seiner Aktion; mit Rutschen verschiebt sich diese Zuordnung. Die feste Regel ergibt hier „schadet“.",
    "Bäume: kein klarer Effekt": "Ein Baum der Tiefe 5 mit der letzten Aktion als Hinweis und acht Läufen des Experten: Die feste Regel ergibt keinen klaren Effekt; im Mittel über die 40 Labyrinthe ist der Regret mit Hinweis kleiner (15,17 gegen 10,66), aber nur in 6 von 40 Labyrinthen um mehr als 1,0 besser und in 6 schlechter.",
    "1-NN: Gewicht des Hinweises": "Ein 1-NN mit dem Schrittzähler als Hinweis und drei Läufen: Beim Gewicht 1 (Standard) ergibt die feste Regel „schadet“. Der Regler „Gewicht des Hinweises“ (nur hier wirksam) zeigt, dass es am Gewicht hängt: bei 0,1 und 0,5 ergibt sie keinen klaren Effekt, ab 1 „schadet“.",
}
