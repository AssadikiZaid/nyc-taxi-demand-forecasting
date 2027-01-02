# Notes d'entretien

Ce document prépare la présentation du projet, à un jury ou à un recruteur. Chaque chiffre
vient d'un run reproductible du dépôt (voir `docs/results.md`, `docs/data_quality.md`,
`docs/data_notes.md` et `docs/decisions.md`, décisions D-001 à D-026).

## 1. Le pitch en 3 minutes

> Je prévois la demande de taxis jaunes à New York, heure par heure et zone par zone, pour
> les 24 heures suivantes, avec un intervalle de confiance à 80 % (quantiles P10, P50, P90).
>
> Les données sont publiques : 158 millions de courses de la TLC sur 44 mois, que je nettoie
> et agrège avec PySpark en un panel complet de 263 zones par heure, zéros compris,
> enrichi de la météo et du calendrier.
>
> J'ai comparé quatre approches sur un backtest à origine glissante : une prévision par
> jour pendant toute une année de test, sans fuite d'information. Le LightGBM global à
> variables de retard l'emporte nettement : 14,8 % d'erreur relative (WAPE) contre 22,8 %
> pour la baseline saisonnière, avec des intervalles calibrés à 80 %. Prophet et le TFT font
> moins bien, et j'explique pourquoi.
>
> Le modèle est servi par une API FastAPI conteneurisée, déployée automatiquement par
> GitHub Actions sur Render, avec une interface web. Chaque mois, un DAG Airflow ingère le
> nouveau mois, produit un rapport de dérive Evidently et réentraîne un challenger, qui ne
> remplace le champion que s'il fait mieux. En octobre 2026, une dérive a déclenché un
> réentraînement et le challenger a été promu.

## 2. L'architecture, brique par brique

| Brique | Rôle | Pourquoi ce choix |
| --- | --- | --- |
| PySpark | Nettoyer et agréger 3 à 4 millions de courses par mois | Traitement mois par mois, mémoire bornée, passerait tel quel sur un cluster |
| Panel complet | Une ligne par zone et par heure, 0 s'il n'y a pas de course | Sans les zéros, « 24 lignes avant » n'est pas « 24 heures avant » : les lags seraient faux |
| Backtest glissant | 365 origines quotidiennes, 4 blocs de 3 mois | Reproduit l'usage réel, couvre toutes les saisons |
| MLflow | Un run parent par modèle, un run enfant par bloc, registre avec alias `champion` | Traçabilité : chaque chiffre du README est retrouvable |
| FastAPI + Docker | API et page web, image en deux étapes sans Spark ni PyTorch | Image légère, démarrage rapide |
| GitHub Actions | CI (ruff, pytest), backtests lourds, déploiement, DAG mensuel | Gratuit pour un dépôt public, 4 cœurs et 16 Go par job |
| Render | Héberge le conteneur gratuitement | Cloud Run exige une carte bancaire (D-025) ; l'image tournerait dessus sans changement |
| Airflow | Orchestration mensuelle | Lancé par GitHub Actions avec `airflow dags test`, sans serveur à payer |
| Evidently | Dérive des entrées du modèle et de la cible | Déclenche un réentraînement hors calendrier |

## 3. Données et pipeline : ce qu'il faut savoir raconter

**Le fuseau horaire (D-009).** Les horodatages TLC sont en heure locale de New York, sans
fuseau. J'indexe le panel en heures UTC, parce qu'en UTC chaque heure existe exactement une
fois : un lag de 24 lignes vaut toujours 24 heures. Au passage à l'heure d'été, l'heure
02:00 n'existe pas ; au passage à l'heure d'hiver, l'heure 01:00 est répétée et je répartis
ses courses à parts égales entre les deux heures UTC.

**Les règles de nettoyage, révisées après avoir regardé les données (D-013, D-016).**
Trois découvertes ont changé les règles naïves :
- le fournisseur 7 n'enregistre jamais l'heure de dépose : la règle « durée nulle = erreur »
  supprimait toutes ses courses, une baisse artificielle qui aurait ressemblé à une tendance ;
- 2,6 % des courses ont une distance nulle, surtout des courses à tarif forfaitaire (flex
  fare) bien réelles ;
- des annulations comptables dupliquent des courses (même course avec un tarif opposé).
- Enfin, les courses qui chevauchent le passage à l'heure d'hiver semblent avoir une durée
  négative : en novembre 2025, 1 423 courses écartées à tort, ramenées à 4 en version 3.

Résultat : 97,76 % des courses gardées, chaque règle comptée dans un rapport qualité, et
deux contrôles bloquants par mois (une ligne par zone et heure, autant de courses dans le
panel que de courses gardées).

**Performance (D-015).** Sur mon PC (8 Go), le premier run prenait 20 minutes par mois à
cause de la mémoire. Dédoublonnage sur un hachage de 64 bits au lieu de 20 colonnes et
mémoire du driver adaptée : environ 45 secondes par mois, mêmes résultats.

**Ce que l'analyse exploratoire a montré.**
- La demande a augmenté de 19,9 % en 2025 (Manhattan +9 à +22 % par mois, les autres
  arrondissements plus que doublés), puis baissé de 4,8 % en 2026 : des changements de
  niveau que seuls les modèles à variables de retard suivent bien.
- Les 50 zones les plus actives font 91,8 % des courses : ce sont elles qu'on prévoit (D-022).
- La pluie augmente légèrement la demande (+4,4 % en forte pluie), les tempêtes de neige
  l'effondrent (25 800 courses le 23 février 2026 contre environ 120 000 un jour normal).
- Du 21 au 24 septembre 2023, il manque 90 % des courses : un trou de données de la TLC,
  pas une chute de demande.

## 4. L'évaluation : le cœur du projet

**Protocole (D-020).** Chaque jour de l'année de test (septembre 2025 à août 2026), à
minuit heure de New York, on prévoit les 24 heures suivantes avec uniquement les heures
passées. Les modèles sont réentraînés tous les 3 mois sur tout l'historique antérieur :
4 blocs, 365 prévisions par zone. Par rapport à un simple découpage train/test, on
évalue sur toutes les saisons et dans les conditions réelles d'usage.

**Test anti-fuite.** Pour une origine donnée, je calcule les prévisions deux fois, la
seconde après avoir remplacé toutes les courses postérieures à l'origine par des nombres
aléatoires : les prévisions doivent être identiques. Le test tourne pour les quatre
modèles. Les variables de retard utilisent t − 24 h ou plus, toujours avant l'origine
quand l'horizon est de 24 heures.

**Métriques.**
- WAPE plutôt que MAPE : le MAPE explose quand la demande est nulle, le WAPE (erreur
  absolue totale / demande totale) pondère naturellement les heures chargées.
- MASE : erreur rapportée à celle de la prévision naïve « même heure la semaine
  dernière » ; en dessous de 1, on bat la règle naïve.
- Pinball loss pour chaque quantile, couverture de l'intervalle P10–P90 (cible 80 %) et
  largeur moyenne : un intervalle bien calibré n'est ni trop étroit ni inutilement large.

**Calibration conforme (D-023).** LightGBM couvrait 76 % au lieu de 80 %. J'élargis
l'intervalle par conformalized quantile regression, calculée sur les deux mois de
validation mis de côté : la couverture passe à 79,9 %, sans toucher à la médiane.

## 5. Les modèles et les résultats

| Modèle | WAPE | MAE (courses/h) | Couverture P10–P90 |
| --- | ---: | ---: | ---: |
| Baseline saisonnière (même heure, semaine précédente) | 22,8 % | 21,6 | 79,8 % |
| Prophet (un modèle par zone) | 31,3 % | 29,7 | 73,0 % |
| TFT (Darts) | 21,2 % | 20,1 | 63,3 % |
| LightGBM avec météo | 15,0 % | 14,2 | 79,9 % |
| **LightGBM sans météo (servi)** | **14,8 %** | **14,0** | **79,8 %** |

**Pourquoi LightGBM gagne.** Un seul modèle pour les 50 zones (la zone est une variable
catégorielle) : les zones apprennent les unes des autres. Les variables de retard (24 h,
48 h, 72 h, une et deux semaines, moyennes glissantes) transmettent le niveau récent, donc
le modèle suit les changements de niveau de 2025-2026. Un booster par quantile, entraîné
avec la pinball loss.

**Pourquoi Prophet perd.** Il n'utilise pas les valeurs récentes : il ajuste une tendance
et des saisonnalités sur l'historique, puis les extrapole pendant 3 mois. Quand le niveau
change, il ne le voit pas. J'ai essayé de l'ajuster sur log(1 + y) : c'était pire
(32,1 %), j'ai donc gardé la version de base et documenté l'essai.

**Le TFT.** Il bat la baseline de peu. Entraîné sur processeur avec un budget limité
(20 époques, fenêtres échantillonnées), il est sous-entraîné et ses intervalles sont trop
étroits. Avec un GPU et plus d'époques, il ferait sans doute mieux ; je le présente
honnêtement comme une limite.

**La météo ne sert à rien ici (D-024).** Avec la météo observée, LightGBM fait 15,0 % ;
sans, 14,8 %. Les courses des jours précédents portent déjà l'information à cette échelle,
et les tempêtes qui comptent sont trop rares pour être apprises. Conséquence pratique : le
modèle servi n'a besoin d'aucune prévision météo, et l'hypothèse de « météo parfaite » du
backtest disparaît.

## 6. La mise en production

- **Ce que sert l'API.** La TLC publie avec environ deux mois de retard : prévoir
  « demain » est impossible avec ces données. L'API rejoue donc l'année de test : pour
  n'importe quel jour, elle renvoie la prévision faite à minuit, à côté de ce qui s'est
  passé, avec le modèle du bloc qui contient ce jour (exactement les prévisions du
  backtest).
- **Le bundle.** Les 4 modèles, l'historique récent avec ses variables déjà calculées, les
  zones et les métriques, construits en CI.
- **512 Mo de mémoire.** L'instance gratuite de Render est petite : en précalculant les
  variables, en ne gardant que les colonnes utiles en float32 et en ne copiant que les
  lignes de la journée demandée, le pic mémoire est passé de 536 Mo à environ 400 Mo.
  L'image est testée avec cette limite avant d'être publiée.
- **CI/CD.** Chaque push lance ruff et 148 tests. Le workflow Deploy construit le bundle et
  l'image, la teste, la publie sur GitHub Container Registry et déclenche le redéploiement
  sur Render.

## 7. Monitoring et réentraînement

Le DAG Airflow mensuel (D-026) : ingestion du nouveau mois, panel Spark, table de base,
rapport Evidently, décision, réentraînement.
- **Dérive.** Evidently compare la distribution des entrées du modèle (variables de
  retard) et de la cible du nouveau mois aux 12 mois précédents ; sur des échantillons
  aussi grands, il utilise la distance de Wasserstein normalisée. Le jeu de données
  « dérive » si au moins la moitié des colonnes dérivent.
- **Quand réentraîner.** Tous les trimestres, comme dans le backtest, ou dès qu'il y a
  dérive.
- **Champion et challenger.** Le challenger est entraîné sur tout l'historique avant le
  mois ; les deux modèles prévoient chaque jour du mois, qu'aucun n'a vu ; le challenger
  n'est promu que si son WAPE est inférieur ou égal.
- **Résultats réels.** Septembre 2026 : réentraînement prévu, challenger à 15,0 % contre
  14,95 % pour le champion, champion gardé. Octobre 2026 : 67 % des colonnes en dérive,
  réentraînement déclenché, challenger à 11,75 % contre 11,78 %, promu.
- **Pourquoi Airflow dans GitHub Actions.** Un serveur Airflow permanent coûte de
  l'argent ; `airflow dags test` exécute le même DAG sans ordonnanceur. Airflow a son propre
  environnement car il impose pandas 3, incompatible avec PySpark 4.2.

## 8. Limites et pistes (V2)

- Données publiées avec deux mois de retard : pas de prévision en temps réel. En
  production réelle, il faudrait un flux de courses en direct.
- La météo d'un seul point (Central Park), et observée plutôt que prévue ; ici sans impact
  puisque le modèle servi ne l'utilise pas.
- TFT sous-entraîné faute de GPU.
- Les intervalles des sommes (ville entière) ne sont pas la somme des intervalles : il
  faudrait un modèle au niveau agrégé ou une réconciliation hiérarchique.
- Les taxis verts et les VTC (Uber, Lyft) ne sont pas couverts ; les ajouter donnerait une
  vision complète de la demande de mobilité.
- Un test de Diebold-Mariano formaliserait l'écart entre LightGBM et la baseline.

## 9. Questions probables

**Pourquoi PySpark pour quelques gigaoctets ?** Sur un PC, pandas suffirait mois par mois,
mais Spark garde la mémoire bornée quelle que soit la période et passe sur un cluster sans
réécriture. Le gain réel est venu de l'optimisation (20 min → 45 s par mois), pas de l'outil.

**Comment êtes-vous sûr qu'il n'y a pas de fuite ?** Par construction (lags ≥ 24 h,
modèles réentraînés avant chaque bloc) et par un test automatique qui corrompt le futur et
vérifie que les prévisions ne bougent pas.

**Pourquoi le WAPE ?** La demande peut être nulle ; le MAPE serait infini ou instable, le
WAPE reste défini et correspond à ce qui coûte : les erreurs en volume.

**Votre modèle bat-il vraiment la baseline ?** Oui, sur chaque bloc : WAPE de 14,8 %
± 1,2 point entre blocs, contre 22,9 % ± 3,6 points pour la baseline.

**Pourquoi ne pas servir le TFT ?** Moins précis, intervalles mal calibrés, et il
alourdirait l'image de plusieurs gigaoctets (PyTorch) pour rien.

**Que se passe-t-il si la demande change brutalement ?** Les variables de retard suivent
le nouveau niveau dès le lendemain ; Evidently détecte la dérive et déclenche un
réentraînement, comme en octobre 2026.

**Combien ça coûte ?** Rien : GitHub Actions est gratuit pour un dépôt public, Render a une
instance gratuite, MLflow tourne en local.

**Qu'avez-vous fait vous-même ?** Je peux parler de chaque choix de ce document : le
protocole, les règles de nettoyage révisées après analyse, le choix de LightGBM sans météo,
la calibration, le passage à Render.

## 10. À mettre à jour sur le CV

Remplacer « API FastAPI conteneurisée sur Cloud Run » par « API FastAPI conteneurisée
(Docker), déployée sur Render ». Tout le reste du CV est démontré dans le dépôt.
