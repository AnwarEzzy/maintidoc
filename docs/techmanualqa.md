# Adaptation avec des extraits audités

Le corpus TechManualQA-700 est publié par Tomislav Duricic et ses coauteurs sous
CC BY 4.0. L'archive contient les résultats de l'audit pour un sous-ensemble des
questions. L'import conserve les réponses jugées correctes et ancrées dans le
manuel par les deux annotateurs, ou les extraits procéduraux jugés corrects par
les deux annotateurs. Le fichier original et ses annotations sont conservés
dans l'archive téléchargée, exclue de Git.
[Source et licence](https://doi.org/10.5281/zenodo.17410809)

Chaque question comporte un extrait positif et huit extraits d'autres manuels
du même groupe. Les négatifs sont déterminés automatiquement par l'identité du
manuel demandé. L'audit humain porte sur les questions et les extraits positifs.
Les paires négatives sont dérivées et leur pertinence mériterait une relecture.
Le manifeste donne pour chaque candidat son manuel, sa page et son identifiant
dans la publication. Les quatre manuels réservés au test sont Bosch oven,
Ford Mach-E, Makita drill et Prusa 3D printer.

L'entraînement contient 160 questions et 1 440 paires. Le test contient 41
questions et 369 paires. Les textes des deux groupes sont disjoints.
Le benchmark est en anglais. Le backbone mMiniLM est multilingue et reste figé.
Seule la tête linéaire de classement est entraînée.

| Configuration | nDCG@5 | MRR@10 |
| --- | ---: | ---: |
| Fusion seule | 1,0000 | 1,0000 |
| MiniLM standard | 0,9730 | 0,9634 |
| MiniLM adapté | 1,0000 | 1,0000 |

Ces résultats portent sur neuf candidats et des extraits de réponse courts.
Les négatifs d'autres manuels et la mention du manuel dans la question rendent
la tâche facile. Le modèle adapté égale la fusion seule. Les scores ne mesurent
pas la robustesse sur des pannes réelles ni la génération de réponses.
Le corpus comprend des appareils grand public, outils et véhicules. Une
validation métier sur deux familles de machines et des négatifs difficiles
reste nécessaire pour le rendu définitif.

Le rapport numérique est dans `eval/techmanualqa-report.json`.
La tête adaptée est dans `models/techmanualqa-reranker.json`.
Pour l'utiliser, configurer `MAINTIDOC_RERANKER=adapted` et
`MAINTIDOC_RERANKER_HEAD=models/techmanualqa-reranker.json`.
La fusion seule reste sélectionnée par défaut.

## Reproduction

```powershell
Invoke-WebRequest https://zenodo.org/records/17410809/files/TechManualQA_700.zip -OutFile data/processed/TechManualQA_700.zip
uv run python -m scripts.import_techmanualqa data/processed/TechManualQA_700.zip
docker compose run --rm --no-deps -T app python -m scripts.benchmark_stage2 --dataset data/processed/techmanualqa/techmanualqa.json --output data/processed/techmanualqa --head data/processed/techmanualqa/reranker.json
```

L'import vérifie l'empreinte MD5 publiée de l'archive.
Les manifestes, données dérivées, scores et rapports sont dans
`data/processed/techmanualqa`. L'empreinte SHA-256 des exemples est inscrite
dans la tête versionnée et le rapport.

## Variante avec des passages du même manuel

L'option `--same-manual` introduit jusqu'à quatre extraits d'autres pages du
manuel demandé parmi les huit candidats négatifs. Chaque extrait correspond
à une autre question auditée. Le classement doit donc distinguer des passages
qui concernent le même équipement. Les manuels d'entraînement et de test
restent disjoints.

```powershell
uv run python -m scripts.import_techmanualqa data/processed/TechManualQA_700.zip --same-manual --output data/processed/techmanualqa-same-manual
docker compose run --rm --no-deps -T app python -m scripts.benchmark_stage2 --dataset data/processed/techmanualqa-same-manual/techmanualqa.json --output data/processed/techmanualqa-same-manual --head data/processed/techmanualqa-same-manual/reranker.json
```

Ce protocole produit 634 candidats négatifs du même manuel à l'entraînement
et 158 au test. Leurs étiquettes de pertinence sont dérivées automatiquement.
Un extrait associé à une autre question peut aussi aider à répondre à la
question cible. La validation humaine de ces étiquettes et un corpus
représentatif du contexte de maintenance restent nécessaires pour généraliser
les résultats.

| Classement | nDCG@5 | MRR@10 |
| --- | ---: | ---: |
| Fusion seule | 0,9400 | 0,9195 |
| MiniLM standard | 0,9410 | 0,9215 |
| MiniLM adapté | 0,9368 | 0,9154 |

Le classement standard est légèrement devant la fusion seule sur ces
41 questions. L'adaptation obtient un score inférieur aux deux références.
La fusion seule reste activée par défaut.
[Rapport complet](../eval/techmanualqa-same-manual-report.json) et
[poids de l'expérience](../models/techmanualqa-same-manual-reranker.json).
