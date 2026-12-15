# Kausale Verwechslung: Wann schadet ein Hinweis? – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-kausale-verwechslung-demo.streamlit.app/)**

Fünftes Stück der Reihe „Imitation Learning: Lernen aus Demonstrationen“ in der „Konzepte“-Linie der Website „Sebastian Hanisch – Operations Research und Machine Learning“.
Vorgänger sind „Verhaltensklonen“, „Verteilungsverschiebung“, „DAgger“ und „Wie viele Demonstrationen reichen?“. Das Vehikel ist dasselbe **Lagerroboter-Labyrinth** mit demselben Experten (Value Iteration) und denselben drei Lernern (Tabelle, 1-NN, flacher Baum).
Neu ist ein **Hinweis** im Anzeigefeld des Roboters, den der Experte nicht benutzt (seine letzte Aktion oder die Zahl der bisherigen Schritte). Die Frage: **Wann schadet ein solcher Hinweis**, wenn der Lerner im Einsatz aus dem Gleichschritt mit den Demonstrationen gerät?

## Warum dieses Problem

In den Demonstrationen läuft der Hinweis im Gleichschritt mit dem Experten: Er ist durch dessen Weg festgelegt (ohne Rutschen gehört zu jeder Schrittzahl genau ein Feld mit einer Aktion). Ein Lerner, der den Hinweis als Eingabe bekommt, kann sich darauf stützen.
Im Einsatz entsteht der Hinweis aus dem **eigenen** Verlauf des Lerners, und der weicht (hier: durch Rutschen) vom Gleichschritt ab; die flachen Bäume (Tiefe 3 und 5) weichen auch ohne Rutschen vom Weg des Experten ab (Regret 55,60 bzw. 23,25 ohne Hinweis). Die Demo misst, wo das schadet, wo nicht, was die Trefferquote davon zeigt und was die Abhilfen kosten.
Die Kernbotschaft (D2), so weit gemessen: **Der Hinweis schadet nicht immer.** Bei 10 % Rutschen und Gewicht 1 ergibt die feste Regel „schadet“ bei der Tabelle (mit der letzten Aktion bis *N* = 21, mit dem Schrittzähler bei allen fünf *N*) und beim 1-NN mit dem Schrittzähler (alle fünf *N*); beim 1-NN mit der letzten Aktion und bei den Bäumen (Tiefe 3, 5, 8) ergibt sie in allen gemessenen Fällen „kein klarer Effekt“.
Ohne Rutschen bleibt der Schaden bei der Tabelle im Einsatz **unsichtbar** (Regret 0), obwohl sie dem Hinweis folgt; der Eingriffstest zeigt es.

## Modell

* **Labyrinth, Experte, Lerner, Rückgabe, Regret:** wie in „Verhaltensklonen“ (Raster 4 bis 12, jedes Feld mit der Wahrscheinlichkeit 10 bis 35 % (Standard 22 %) ein Regal; Rutschen 0 bis 20 %, Standard 10 %: mit dieser Wahrscheinlichkeit geht der Roboter in eine der beiden Querrichtungen;
  Belohnung −1 je Schritt, +9 beim Betreten der Packstation; Horizont *T* = 4 · (Zeilen + Spalten)). Die Module `labyrinth.py`, `experte.py`, `lerner.py`, `bewertung.py` und `dagger.py` sind Kopien der gemeinsamen Vehikel-Module (`dagger.py` gekürzt, ohne Gang).
* **Der Hinweis** (`kvv_algorithm.py`): „letzte Aktion“ (Werte 0 bis 3, am Start „keine“) oder „Schrittzähler“ (*t*, die Zahl der bisherigen Schritte). Der Experte wählt nur nach dem Feld. Der Lerner lernt aus Tripeln (Feld, Hinweis, Aktion): Tabelle je (Feld, Hinweis), 1-NN mit Manhattan-Abstand der Felder plus Gewicht · Unterschied der Hinweise
  (Gewicht 0,1; 0,5; 1; 3; 10, Standard 1), flacher Gini-Baum (Tiefe 3, 5, 8) auf Zeile, Spalte und Hinweis. Im Einsatz zeigt der Hinweis den eigenen Verlauf des Lerners.
* **Drei Bedingungen:** **K0** ohne Hinweis, **K1** Hinweis wie in den Demonstrationen, **K2** zufällig gesetzter Hinweis im Datensatz (**Platzhalter**: derselbe Eingang ohne Zusammenhang mit der Aktion).
* **Eingriffstest** (eigenes Maß dieser Demo): Der Hinweis wird bei jedem Schritt zufällig gesetzt, die Politik über die Hinweiswerte gemittelt (letzte Aktion: die vier Aktionen; Schrittzähler: alle Schrittzahlen). Der Regret dieser gemittelten Politik heißt **Regret im Eingriffstest**.
  Die **Empfindlichkeit** (ebenfalls eigen) ist der Anteil der Besuche des Experten vor dem Ziel auf Feldern, auf denen die Wahl des Lerners vom Hinweis abhängt.
* **Abhilfen**, in der Währung **Etiketten** (beschriftete Beispiele): mehr Läufe (N = 55), DAgger mit Hinweis (zehn Runden), und zwei Eingriffe in einer einfachen eigenen Form: **iv1** (zu jedem Beispiel ein Zusatzbeispiel mit zufälligem Hinweis) und **iv4** (zu jedem besuchten Feld alle Hinweise); der Experte beschriftet sie mit der Aktion des Feldes.
  Das sind **nicht** die gezielten Interventionen der Arbeit.
* Die Formeln stehen im Expander **📐 Mathematische Formulierung** der App, ein **🧮 Beispiel von Hand** (Gang aus drei Feldern) daneben.
Gebaut mit Streamlit, Plotly und NumPy.

## Methodik

* **Rückgabe, Regret, Besuche und Empfindlichkeit, exakt:** aus fortgeschriebenen Verteilungen über (Feld, Hinweis) bzw. (Feld, Schritt). Zufällig sind Labyrinth und Läufe des Experten sowie, wo sie vorkommen, die Platzhalter-Hinweise (K2), die zufälligen Hinweise des Eingriffs iv1 und die Läufe des Lerners in DAgger (Zufallsquelle SplitMix64, `kvv_rng.py`).
* **Ausfall:** ein Regret über 5 (Messkonvention dieser Linie, keine Größe aus der Literatur).
* **Die feste Regel** (vorab festgelegt, `ev.urteil`): Der Hinweis **schadet**, wenn der Regret im Mittel über 40 feste Labyrinthe (Zufalls-Seeds 100000 bis 100039) um mehr als 1,0 größer ist **und** in mindestens 30 von 40 Labyrinthen um mehr als 1,0 größer; **hilft** umgekehrt; sonst **kein klarer Effekt**.
  Es ist eine Einstufung, kein Signifikanztest.
* **Messbasis:** Die Messreihen laufen **fest** im 10 × 10-Raster mit 22 % Regalen; aus der Seitenleiste gehen nur Rutschen, Hinweis, Lerner, Zahl der Läufe N und das Gewicht ein. Regler für Kantenlänge, Regalanteil und Zufalls-Seed gelten nur für das **gezeigte** Labyrinth (Abschnitt 1).
  Die Datensätze wachsen ineinander (ein kleineres N nimmt die ersten Läufe). Die Messreihen sind in der App mit `st.cache_*` zwischengespeichert.
* **Literatur:** de Haan, Jayaraman und Levine (2019), „Causal Confusion in Imitation Learning“ (NeurIPS 2019, arXiv 1905.11979): Abschnitt 3 (Confounder), Abschnitt 3.2 (die vorherige Aktion als Teil des Zustands), Abschnitt 4 (gezielte Interventionen als Abhilfe), Proposition 1 (Identifikationsaussage).
  **Die Arbeit wurde nur in einer Wiedergabe durch ein Abrufwerkzeug gelesen (kein Wortlaut), Abbildungen und Zahlen der Anhänge nicht.** Es gibt **keinen Literaturtest**: Proposition 1 ist eine Aussage über Identifikation, keine Zahl, die die Demo nachrechnen könnte.
  Die Zahlen dieser Demo sind eigene Messungen; ein Vergleich mit den Ergebnissen der Arbeit (Bilder, neuronale Netze) wird nicht gezogen.

## Befunde (gemessen, keine Behauptungen)

Messbasis, wenn nichts anderes steht: 40 feste Labyrinthe (10 × 10, 22 % Regale, Zufalls-Seeds 100000 bis 100039), Rutschen 10 %, Mittel des Regrets über die Labyrinthe; „Ausfälle“ zählen einen Regret über 5; die Klammer [a/b/c] zählt die Labyrinthe, in denen der Regret mit Hinweis
um mehr als 1,0 **schlechter**, **besser** bzw. innerhalb der Schwelle gleich ist (K1 gegen K0). *N* = 1, 3, 8, 21, 55 Läufe des Experten. Alle Zahlen stammen aus `tests/test_claims.py`, `tests/test_algorithm.py` bzw. `tests/test_presets.py`.

| Frage | Befund | Test |
|---|---|---|
| Tabelle, letzte Aktion: schadet der Hinweis? | **Ja, bis *N* = 21:** Regret ohne Hinweis 11,16 → 5,08 → 3,00 → 1,22 → 0,35, mit Hinweis 26,74 → 13,91 → 8,26 → 3,28 → 0,83; die Regel ergibt „schadet“ bei *N* = 1, 3, 8 (40 von 40 Labyrinthen schlechter) und 21 (36 von 40), bei *N* = 55 „kein klarer Effekt“ (Unterschied 0,48). Ausfälle bei *N* = 3: 16 → 40. | `test_tabelle_letzte_aktion_schadet_bei_jedem_n_bis_21_und_bei_55_nicht_mehr_klar`, `test_ausfaelle_der_tabelle_bei_3_laeufen` |
| Tabelle, Schrittzähler | **Schadet bei jedem der fünf gemessenen *N* (1 bis 55):** mit Hinweis 61,16 → 50,54 → 35,34 → 21,10 → 10,42 (ohne Hinweis wie oben), in allen 40 Labyrinthen schlechter; auch bei *N* = 55 (10,42 gegen 0,35) reichen mehr Läufe (bis 55) nicht. | `test_tabelle_schrittzaehler_schadet_bei_jedem_n` |
| 1-NN (10 % Rutschen, Gewicht 1) | **Letzte Aktion: kein klarer Effekt** (*N* = 3: 5,59 → 5,30, [9/15/16]; *N* = 1: 12,69 → 11,44). **Schrittzähler: schadet** bei allen fünf *N* (5,59 → 26,45 bei *N* = 3, [39/0/1]; 12,69 → 43,35, 3,03 → 13,02, 1,15 → 6,15 und 0,34 → 2,66 bei *N* = 1, 8, 21, 55). | `test_1nn_letzte_aktion_kein_klarer_effekt_schrittzaehler_schadet` |
| Bäume (Tiefe 3, 5, 8) | **Kein klarer Effekt in allen gemessenen Fällen** (beide Hinweise, alle fünf *N*, Rutschen 10 %). Bei *N* = 3: Tiefe 3 45,99 → 47,03 [3/3/34], Tiefe 5 17,17 → 14,55 [5/7/28], Tiefe 8 3,22 → 3,10 [6/3/31] (letzte Aktion); mit Schrittzähler 45,99 → 46,26, 17,17 → 17,86, 3,22 → 3,88. Der Mittelwert sinkt bei Tiefe 5 mit der letzten Aktion (15,17 → 10,66 bei *N* = 8), aber nur in 6 von 40 Labyrinthen um mehr als 1,0 besser und in 6 schlechter. Das Verdikt „hilft“ wird nirgends erreicht. (Die letzte Aktion geht als vier 0/1-Anzeiger in den Baum ein.) | `test_baeume_kein_klarer_effekt_bei_3_laeufen`, `test_baeume_ueber_alle_n_nie_schadet_und_nie_hilft`, `test_baum_5_mit_letzter_aktion_im_mittel_besser_aber_nicht_klar` |
| Auf wie vielen Besuchen hängt die Wahl des Lerners am Hinweis? (Empfindlichkeit, Eingriffstest) | Tabelle: Empfindlichkeit 0,82 bis 1,00 (letzte Aktion 0,822 → 0,996 mit *N* = 1 → 55, Schrittzähler 0,871 → 0,996); Regret im Eingriffstest 66,30 → 41,65 (letzte Aktion) bzw. 69,39 → 68,93 (Schrittzähler). 1-NN: letzte Aktion 0,05 bis 0,13, Schrittzähler 0,86 bis 0,91. Bäume: 0,02 bis 0,19. | `test_eingriffstest_und_empfindlichkeit_der_tabelle`, `test_1nn_empfindlichkeit_und_eingriffstest`, `test_baeume_empfindlichkeit_bleibt_klein` |
| Ohne Rutschen | **Der Schaden bleibt im Einsatz unsichtbar:** Tabelle, 1-NN und Baum Tiefe 8 haben mit und ohne Hinweis (beide Hinweisarten) den Regret 0,00; die Bäume Tiefe 3 und 5 haben mit dem Schrittzähler in jedem Labyrinth denselben Regret wie ohne Hinweis. Der Eingriffstest zeigt, dass die Tabelle dem Hinweis folgt: Regret 67,54 (letzte Aktion, Empfindlichkeit 0,945) und 71,57 (Schrittzähler, Empfindlichkeit 1,000). Beim Baum Tiefe 5 mit der letzten Aktion ist der Regret mit Hinweis sogar kleiner (23,25 → 12,50, [0/6/34], „kein klarer Effekt“; Ausfälle 13 → 7). | `test_ohne_rutschen_bleibt_der_schaden_der_tabelle_unsichtbar_aber_der_eingriffstest_zeigt_ihn`, `test_ohne_rutschen_bei_1nn_und_schrittzaehler_baeumen_kein_unterschied_im_einsatz`, `test_ohne_rutschen_baum_5_mit_letzter_aktion_hilft_in_6_labyrinthen_nicht_klar`, `test_empfindlichkeit_und_eingriffstest_ohne_rutschen` |
| Andere Rutschwerte (*N* = 3) | Tabelle schadet bei 5 % (2,93 → 8,42; Schrittzähler 32,77) und bei 20 % (7,85 → 20,17; 61,04) in allen 40 Labyrinthen. 1-NN mit Schrittzähler schadet (5 %: 5,41 → 20,40 [37/2/1]; 20 %: 5,84 → 29,46 [39/0/1]), mit der letzten Aktion und die Bäume: kein klarer Effekt. | `test_rutschen_5_und_20_prozent_bei_3_laeufen` |
| Gewicht des Hinweises im 1-NN (*N* = 3) | Mit der letzten Aktion bleibt es bei jedem Gewicht „kein klarer Effekt“ (Regret mit Hinweis 3,67; 3,67; 5,30; 6,94; 6,97 bei Gewicht 0,1; 0,5; 1; 3; 10; Empfindlichkeit 0,012 bis 0,423). Mit dem Schrittzähler schadet es ab Gewicht 1 (4,69; 7,98; 26,45; 28,81; 28,81; Empfindlichkeit 0,015 bis 1,000). Beim Schrittzähler hängt das Verdikt (*N* = 3, 10 % Rutschen) also am Gewicht, das dem Hinweis gegeben wird; für andere Fälle ist das nicht gemessen. | `test_1nn_gewicht_des_hinweises` |
| Zufälliger Hinweis im Datensatz (K2) | Bei sehr wenigen Läufen ist der mittlere Regret von K2 auch dort deutlich höher als ohne Hinweis, wo der echte Hinweis keinen klaren Effekt hat (1-NN, letzte Aktion, *N* = 1: 30,28 gegen 12,69 ohne Hinweis und 11,44 mit echtem Hinweis; nach der festen Regel ist das „kein klarer Effekt“, da K2 nur in 29 von 40 Labyrinthen schlechter ist). Bei der Tabelle und *N* = 3 liegt K2 mit 46,06 über dem echten Hinweis (13,91; ohne Hinweis 5,08). Ohne Rutschen: Tabelle 68,40 → 43,39 → 10,12 → 0,00 → 0,00 (letzte Aktion), mit dem Schrittzähler noch 43,99 bei *N* = 55. Ob K2 und K1 dieselbe Ursache haben, ist nicht gemessen; eine Deutung (Überanpassung an ein Rauschmerkmal) ebenso nicht. | `test_k2_zufaelliger_hinweis_ist_bei_der_tabelle_noch_schlimmer_als_k1`, `test_ohne_rutschen_bleibt_der_schaden_der_tabelle_unsichtbar_aber_der_eingriffstest_zeigt_ihn`, `test_1nn_empfindlichkeit_und_eingriffstest` |
| Trefferquote (*N* = 3) | Auf den Trainingsdaten 1,0000 bei Tabelle und 1-NN, mit und ohne Hinweis. Auf frischen Demonstrationen: Tabelle ohne Hinweis 0,9281, mit der letzten Aktion 0,8904 (Unterschied 0,0377; die App wertet das nach ihrer selbst gewählten Schwelle von 0,05 als „kein Unterschied“), mit dem Schrittzähler 0,6502; 1-NN 0,9628 → 0,9577 bzw. 0,8326. Bäume: Unterschiede unter 0,01 (frisch und Training, beide Hinweise). **Bei der letzten Aktion zeigt die Trefferquote den Schaden der Tabelle nur schwach** (−0,0377, in derselben Richtung wie der Regret, aber unter der Schwelle 0,05), beim Schrittzähler deutlich (−0,2779). | `test_trefferquote_bei_3_laeufen` |
| Abhilfen, Tabelle, letzte Aktion (*N* = 3) | Regret mit Hinweis 13,91 bei 60,1 Etiketten im Mittel (ohne Hinweis 5,08, gleiche Läufe). **Mehr Läufe** (*N* = 55): 0,83 bei 1118,7 Etiketten (ohne Hinweis 0,35). **DAgger** zehn Runden: 5,91 bei 335,1 Etiketten (ohne Hinweis 2,99 bei 282,8; die Runden 0, 1, 2, 5, 10: 26,74, 19,55, 14,34, 8,68, 5,91). **iv1**: 7,39 bei 120,2 Etiketten. **iv4**: 5,08 bei 150,8 Etiketten, **dasselbe wie ohne Hinweis** (die Politik der Tabelle ist dann für jeden Hinweis gleich). | `test_eingriffe_bei_3_laeufen_tabelle_und_1nn`, `test_dagger_tabelle`, `test_mehr_laeufe_reichen_nicht_beim_schrittzaehler`, `test_abhilfen_zeilen_der_standardeinstellung_und_ihr_verdikt` |
| Abhilfen, Tabelle, Schrittzähler | DAgger senkt den Regret in zehn Runden nur von 61,16 auf 44,09 (61,16 → 60,58 → 59,21 → 54,44 → 44,09; 703,0 Etiketten), weit über dem Vergleich ohne Hinweis (2,99). iv1: 49,90 bei 120,2 Etiketten; **iv4: 5,08, aber bei 1874,1 Etiketten** (der Experte beschriftet jedes besuchte Feld mit allen Schrittzahlen). Mehr Läufe: 10,42 bei 1118,7. | `test_eingriffe_bei_3_laeufen_tabelle_und_1nn`, `test_dagger_tabelle`, `test_mehr_laeufe_reichen_nicht_beim_schrittzaehler` |
| Abhilfen, 1-NN und Baum Tiefe 5 | 1-NN, letzte Aktion: DAgger mit Hinweis 11,44 → 2,52 gegen ohne Hinweis 12,69 → 2,66; Schrittzähler: 43,35 → 7,89. iv4 stellt bei 1-NN den Regret ohne Hinweis her (5,59, bei 150,8 bzw. 1874,1 Etiketten); bei den Bäumen liegen iv1 und iv4 im Bereich von K0 und K1 (Tiefe 5, letzte Aktion: iv1 15,01, iv4 15,84, K1 14,55, K0 17,17); für andere Bäume ist das nicht in der Tabelle belegt. | `test_dagger_1nn_und_baum5`, `test_eingriffe_bei_3_laeufen_tabelle_und_1nn`, `test_iv4_gleicht_bei_tabelle_und_1nn_k0_in_jedem_labyrinth` |
| Standardfall der App (Seed 55, Tabelle, letzte Aktion, 3 Läufe, 10 % Rutschen) | Regret 17,32 mit Hinweis gegen 6,68 ohne; Regret im Eingriffstest 66,18, Empfindlichkeit 0,864; 63 Etiketten. Die Presets „Schaden unsichtbar“ (ohne Rutschen: 0,00 mit und ohne Hinweis, im Eingriffstest 68,71), „Schrittzähler“ (53,82 gegen 6,68) „Bäume“ (Baum Tiefe 5, 8 Läufe, in diesem einen Labyrinth 20,46 mit und ohne Hinweis) und „1-NN: Gewicht des Hinweises“ (Schrittzähler, 5,22 ohne gegen 15,80 mit Hinweis, Empfindlichkeit 1,000) stehen im Test; das Gewicht des Hinweises entscheidet dort über „schadet“ (siehe oben). Ein einzelnes Labyrinth sagt wenig; maßgeblich ist das Experiment über 40 Labyrinthe. | `test_presets_seed_55`, `tests/test_presets.py` (u. a. `test_preset_1nn_gewicht_schadet_ab_gewicht_1_aber_nicht_bei_kleinem_gewicht`) |
| Von Hand: ein Gang aus drei Feldern | Rückgabe des Experten *J*\* = 1549/200 = 7,745 (Brüche). Mit der letzten Aktion hat die Tabelle den Regret 20577/32000 ≈ 0,6430 (nur wenn der Roboter im ersten Schritt rutscht, Wahrscheinlichkeit 1/10: dann steht er mit dem Hinweis „Osten“ auf einer nie gesehenen Eingabe), mit dem Schrittzähler 2429/1600 ≈ 1,5181; im Eingriffstest ≈ 8,1002. Unabhängig vom Kern gerechnet, gegen den Kern verglichen. | `test_der_gang_hat_die_rueckgabe_1549_durch_200_von_hand`, `test_w_von_hand_und_regret_der_letzten_aktion_20577_durch_32000`, `test_regret_des_schrittzaehlers_2429_durch_1600_und_im_eingriffstest_8_1002` |

## Ehrliche Grenzen

* **Ein Labyrinthtyp, ein Experte, drei Lerner.** Die Zahlen gelten für 10 × 10 mit 22 % Regalen und 40 festen Labyrinthen; die Rutschwerte 0, 5, 10 und 20 % sind gemessen, andere nicht. Signifikanztests gibt es nicht; „schadet“, „hilft“ und „kein klarer Effekt“ sind eine feste Einstufung (Schwelle 1,0 im Regret, mindestens 30 von 40 Labyrinthen).
* **Der Hinweis ist ein Merkmal im Anzeigefeld, kein Bild.** In der Arbeit von de Haan, Jayaraman und Levine stecken die Ursachen verdeckt in einem hochdimensionalen Zustand; hier steht dem Lerner jedes Merkmal offen. Es wird nichts über neuronale Netze oder Bilder gesagt. Der Schrittzähler als Hinweis ist eine eigene Wahl dieser Demo.
* **Nur Rutschen** (Übergangsrauschen) bringt den Lerner aus dem Gleichschritt; andere Wege (etwa ein Experte, der sich irrt) sind nicht untersucht.
* **Die Aussagen gelten für die gemessenen Lerner.** „Flache Bäume (Tiefe 3, 5, 8)“ zeigen in den gemessenen Fällen keinen klaren Effekt; das ist keine Aussage über andere Tiefen oder andere Lerner. Die Bäume brechen Gleichstände in der Gini-Auswahl zugunsten des ersten Merkmals (Zeile, Spalte vor Hinweis) auf; ob das ihr Verhalten erklärt, ist nicht untersucht.
  Warum die Tabelle und der 1-NN mit Schrittzähler dem Hinweis folgen, die Bäume aber kaum, ist eine **Hypothese**; gemessen sind nur die Empfindlichkeit und beim 1-NN das Gewicht des Hinweises (siehe oben).
* **Empfindlichkeit und Eingriffstest sind eigene Maße.** Sie messen, ob die Wahl des Lerners vom Hinweis abhängt, nicht, ob der Hinweis kausal ist. Die Eingriffe iv1 und iv4 sind einfache eigene Formen und nicht die gezielten Interventionen der Arbeit; die Währung (Etiketten) zählt nicht alle Kosten
  (der Experte beschriftet bei iv1 und iv4 auch Felder, die er nie besucht hat).
* **„Ausfall“** (Regret über 5) ist eine Messkonvention dieser Linie, keine Größe aus der Literatur.
* **Keine Aussage der Literatur wird nachgerechnet.** Proposition 1 (de Haan et al.) ist eine Identifikationsaussage, kein Literaturtest; die Arbeit wurde nur in einer Wiedergabe gelesen.
* **Zufallsquelle SplitMix64** (eigene Implementierung): ein Zufalls-Seed liefert auf Windows und Linux dieselben Labyrinthe und Läufe. Ein Linux-Lauf der Tests steht noch aus.

## Verifikation

Die Suite hat 152 Tests (`pytest --collect-only -q tests`), alle bestanden auf Windows mit Python 3.14; die Linux-CI läuft mit Python 3.12, ist aber noch nicht gelaufen.

* **Kern gegen Handrechnung** (`tests/test_algorithm.py`): der Gang aus drei Feldern mit Brüchen unabhängig vom Kern (Rückgabe des Experten, Regret mit letzter Aktion und mit Schrittzähler, Eingriffstest), Tripel, Platzhalter, Eingriffe, 1-NN-Abstände mit Gewicht, Baumauswahl bei Gleichstand, vektorisierte Vorhersage gegen Einzelaufruf.
* **Orakel** (`tests/test_oracle_hinweis.py`): exakte Rückgabe gegen Aufzählung aller Pfade (kleines Labyrinth, kurzer Horizont, beide Hinweise, drei Lerner) und gegen 6000 Monte-Carlo-Läufe (Toleranz 5 Standardfehler), auch mit zufällig gesetztem Hinweis gegen die Rückgabe der gemittelten Politik; jede Politik ist eine Verteilung; die gekürzte DAgger-Fassung ohne Hinweis gegen die Zahlen der Demo „DAgger“ (Regret 11,16, 7,55, 5,63, 4,58, 2,99).
* **Eigenschaften** (`tests/test_eigenschaften_hinweis.py`): der Experte hat mit jedem Hinweis Regret 0; K0 ist der Lerner der Stücke 1 bis 4 (auf 1e-9) und für beide Hinweisarten gleich; iv4 macht die Tabelle unabhängig vom Hinweis; die Politik im Eingriffstest ist Markow auf dem Feld; ohne Rutschen unsichtbarer Schaden; Empfindlichkeit zwischen 0 und 1.
* **Randfälle** (`tests/test_edge_cases.py`: die Ecken von Kantenlänge, Regalanteil, Rutschen und Läufen), **Verdikte** (`tests/test_verdicts.py`: Schwellen genau, 29 gegen 30 Labyrinthe, „nur n“, jeder Zweig), **Zahlen der README** (`tests/test_claims.py`), **Presets** (`tests/test_presets.py`).
* **Oberfläche:** AppTest-Rauchtest (jeder Button, jeder Regler an Minimum und Maximum, jeder Lerner, jeder Hinweis, das Gewicht inklusive des ausgegrauten Zustands, alle Minima und alle Maxima zugleich), Layout (Schnellstart oben, fester Kopf, aktives Preset hervorgehoben) und Footer.
* **Nicht geprüft:** Die Seite wurde im Browser noch nicht angesehen; die Links auf die Kausal-Demos sind nur per HTTP geprüft.

## Dateistruktur

| Datei | Zweck |
|---|---|
| `.github/workflows/tests.yml` | CI: Push, Pull Request, wöchentlicher Canary |
| `.gitignore` | venv, Caches, Streamlit-Secrets |
| `.streamlit/config.toml` | Streamlit-Einstellungen (keine Nutzungsstatistik) |
| `app.py` | Streamlit-App |
| `bewertung.py` | Rückgabe, Regret, Besuche (exakt aus Zustandsverteilungen) |
| `dagger.py` | Läufe des Experten und DAgger (gekürzt) |
| `experte.py` | Value Iteration, Experte |
| `kvv_algorithm.py` | Hinweis, Lerner mit Hinweis, exakte Bewertung im Raum (Feld, Hinweis), Eingriffstest, Platzhalter, Eingriffe, Messreihen |
| `kvv_constants.py` | Regler-Grenzen, feste Annahmen, Farben, Presets |
| `kvv_evaluation.py` | Analyse eines Labyrinths, die feste Regel, Verdikte, Abhilfen-Tabelle |
| `kvv_layout.py` | Fester Kopf (Stylesheet) |
| `kvv_presets.py` | Permalink (Begrenzen), Presets, Zufalls-Seed-Button |
| `kvv_rng.py` | Zufallsquelle SplitMix64 |
| `kvv_visualization.py` | Plotly-Abbildungen (Achsen gesperrt) |
| `labyrinth.py` | Labyrinth, Übergangsmodell, Läufe |
| `lerner.py` | Tabelle, 1-NN, flacher Gini-Baum |
| `requirements-dev.txt` | Laufzeit plus pytest |
| `requirements.txt` | Laufzeit-Bibliotheken (ungepinnt) |
| `tests/` | Handrechnung, Orakel, Eigenschaften, Randfälle, Verdikte, Zahlen der README, Presets, Layout, AppTest-Rauchtest, Footer, Laufzeit-Importe |

## Bewusst nicht umgesetzt

* **Die gezielten Interventionen der Arbeit** (Graph lernen, Hinweise gezielt setzen): die Demo hat nur die einfachen Eingriffe iv1 und iv4.
* **Bilder und neuronale Netze:** die Lerner sind klein, damit jede Zahl nachrechenbar bleibt.
* **Ein Regler für Kantenlänge, Regalanteil oder Zufalls-Seed der Messreihen:** sie laufen fest im 10 × 10-Raster mit den 40 Labyrinthen.
* **Experte mit Beschriftungsfehlern, andere Störungen als Rutschen:** eigene Befunde, würden das Stück verbreitern.
* **Ein Signifikanztest für „schadet“:** die feste Regel ist eine Einstufung.
* **PDF-Export:** nicht vorhanden.

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Gebaut mit Streamlit, Plotly und NumPy.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).
