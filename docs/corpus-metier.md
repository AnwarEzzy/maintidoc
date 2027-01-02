# Corpus pilote de maintenance industrielle

Le corpus évalue le classement de passages documentés pour deux familles
d'équipements. Les publications originales sont téléchargées localement.
Le dépôt contient des reformulations et leurs références de page.

| Publication | Périmètre | Groupe | Fichier local attendu |
| --- | --- | --- | --- |
| [Improving Pumping System Performance](https://www.energy.gov/sites/prod/files/2014/05/f16/pump.pdf) | Pompes centrifuges | Entraînement | `pumps-doe.pdf` |
| [Improving Compressed Air System Performance](https://www1.eere.energy.gov/manufacturing/tech_assistance/pdfs/compressed_air_sourcebook.pdf) | Compresseurs et distribution d'air | Entraînement | `air-doe.pdf` |
| [Improving Sewage Pump System Performance](https://www.energy.gov/sites/prod/files/2014/05/f16/case_study_sewage_pump.pdf) | Station de pompage de Trumbull | Test | `pumps-trumbull.pdf` |
| [FUJIFILM Compressed Air System Energy-Reduction Strategy](https://www.energy.gov/sites/default/files/2014/05/f16/fujifilm_case_study.pdf) | Réseau d'air comprimé de Dayton | Test | `air-fuji.pdf` |

Les guides et cas industriels sont publiés par le Department of Energy
américain. Les numéros indiquent les pages du fichier PDF, comptées à partir
de 1. Chaque note contient une reformulation, un repère textuel à retrouver
sur la page et deux formulations d'une même question, en français et en
anglais. Le script confirme chaque repère dans le PDF et enregistre son
empreinte SHA-256. La vérification du repère permet de retrouver la source.
Une relecture métier indépendante reste utile pour confirmer la pertinence
des candidats.
[Notes et pages](../eval/corpus-metier-notes.tsv)

## Protocole

L'entraînement utilise **20 sujets** et **40 questions** bilingues. Chaque
question classe les 20 passages de son groupe, soit **800 paires
question-passage**. Le test utilise **12 sujets**, **24 questions** et
**288 paires** sur deux documents différents. Les deux versions linguistiques
d'un sujet restent ensemble. Parmi les candidats, le passage rédigé pour la
question reçoit le grade 1. Les autres passages sont des candidats négatifs
de son groupe, dont plusieurs abordent le même équipement. Cela mesure le
classement de notes sourcées en conditions contrôlées. L'expérience utilise un
contexte d'équipement textuel et n'évalue ni l'analyse de photos ni la
génération des réponses.

Les 800 paires reposent sur 20 sujets et comprennent des formulations
bilingues et des candidats réutilisés. Une évaluation plus large sur des
manuels constructeurs et une revue indépendante des jugements permettent de
tester leur représentativité.

## Résultats mesurés

| Classement | nDCG@5 global | MRR@10 global | nDCG@5 français |
| --- | ---: | ---: | ---: |
| Fusion seule | 0,9692 | 0,9583 | 0,9692 |
| MiniLM standard | 0,9792 | 0,9722 | 0,9583 |
| Tête adaptée | 0,9792 | 0,9722 | 0,9583 |

La tête adaptée égale MiniLM standard sur ce test. Sur les 12 questions en
français, la fusion seule obtient le meilleur nDCG@5. La fusion seule reste
le réglage par défaut de MaintiDoc. L'évaluation a duré environ 40 secondes
dans Docker. [Rapport chiffré](../eval/industrial-pilot-report.json)
et [poids de la tête entraînée](../models/industrial-pilot-reranker.json).

## Reproduction

Télécharger les quatre publications ci-dessus dans
`data/processed/corpus-metier` avec les noms indiqués.

```powershell
uv run python -m scripts.build_industrial_benchmark --pdf-dir data/processed/corpus-metier
docker compose run --rm --no-deps -T app python -m scripts.benchmark_stage2 --dataset data/processed/corpus-metier/industrial-pilot.json --output data/processed/corpus-metier --head data/processed/corpus-metier/reranker.json
```

Le service d'embeddings BGE-M3 doit être démarré. Le dossier local contient le
manifeste des sources et des candidats, les scores et la tête entraînée.
