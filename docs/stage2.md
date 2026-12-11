# Étape 2 — Questions avec photo et classement des sources

Une seconde expérience utilise les extraits audités de TechManualQA.
Sa provenance, ses limites et ses résultats sont décrits dans
[le rapport TechManualQA](techmanualqa.md).

## Démonstration

1. Lancer le groupe `maintidoc` dans Docker Desktop et ouvrir http://127.0.0.1:8501.
2. Choisir `maintenance_demo.pdf` comme document. Si nécessaire, le charger depuis `examples/`.
3. Joindre `examples/mx10-panel.png` avec le bouton de pièce jointe du chat.
4. Demander « Que signifie ce voyant orange ? ». Ouvrir **Sources** et afficher
   la page 1. Le manuel fictif associe STATUS orange fixe à l'inspection du filtre.

L'image de démonstration est l'illustration extraite du manuel fictif. La
seconde démonstration utilise une photo où le voyant est illisible. MaintiDoc
demande une précision. La photo jointe reste dans la conversation temporaire.
La première recherche dans les figures peut prendre quelques minutes pendant
le téléchargement des encodeurs CLIP dans le cache Docker.

## Parcours d'une question avec photo

1. `scripts/photo.py` vérifie le format JPEG, PNG ou WebP, la taille et les
   dimensions, puis normalise l'image en mémoire sans ses métadonnées d'origine.
2. Une image presque uniforme déclenche une demande de précision. Sinon,
   Qwen3-VL décrit les détails visibles et retourne un objet Pydantic. Une
   ambiguïté signalée par le modèle arrête le traitement avant la recherche.
3. `scripts/photo_rag.py` interroge BGE-M3 avec la question et avec la question
   enrichie des observations. OpenCLIP compare aussi la photo aux visuels du
   PDF. L'encodeur [CLIP multilingue](https://huggingface.co/sentence-transformers/clip-ViT-B-32-multilingual-v1)
   compare ensuite la question enrichie aux visuels candidats dans l'espace
   OpenAI CLIP. Les deux classements de pages sont fusionnés. Les passages des
   pages correspondantes rejoignent les candidats. Les vecteurs OpenAI des
   images candidates sont calculés à la demande et conservés en mémoire.
4. La fusion utilise les rangs de chaque recherche. Les scores BGE-M3 et CLIP
   appartiennent à des espaces différents. L'app compare ensuite au plus 20
   passages avec le mode de classement configuré et transmet au plus 5 sources.
5. Qwen produit une réponse structurée avec statut, citations et incertitude.
   Les identifiants de citation sont vérifiés. Les observations de la photo
   aident à trouver les passages et les extraits du manuel étayent la réponse.

## Comparaison des classements

| Configuration | nDCG@5 | MRR@10 |
| --- | ---: | ---: |
| Fusion seule (`none`) | 0,9190 | 0,8917 |
| MiniLM multilingue standard (`base`) | 0,9131 | 0,8833 |
| MiniLM avec tête adaptée (`adapted`) | 0,9039 | 0,8708 |

Les trois modes classent le même ensemble de passages par question. Le nDCG@5
récompense les passages pertinents bien placés parmi les cinq premiers. Le
MRR@10 mesure la position du premier passage pertinent parmi les dix premiers.

L'expérience utilise des manuels fictifs anglais de deux familles : pompes et
compresseurs. Les questions sont en français et en anglais. Les annotations
sont calculées à partir des faits contrôlés qui servent à générer les manuels :
960 paires question-passage pour l'entraînement, puis 240 pour le test, soit
40 questions sur quatre équipements réservés au test. Le test utilise aussi
des formulations propres à ce groupe. Les observations sont des indices
synthétiques, distincts de la réponse attendue. Le benchmark mesure le rang
des passages textuels. Le parcours photo réel est vérifié séparément avec MX-10.

Le modèle multilingue [mMiniLM mMARCO](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1)
fournit les scores de départ. Ses poids restent figés. La partie adaptée est
une tête de classement linéaire apprise sur des paires de passages pertinents
et non pertinents. Elle combine le score du modèle, le rang de recherche et
des indices lexicaux. Les poids, la révision du modèle et l'empreinte du jeu
de données sont dans `models/stage2-reranker.json`.

La fusion seule obtient le meilleur score sur ce test. C'est le mode retenu
par défaut. Pour essayer un autre mode, régler `MAINTIDOC_RERANKER` à `base`
ou `adapted` dans `.env`, puis exécuter `docker compose up -d app`. Les modes
MiniLM téléchargent une première fois les poids dans le cache Docker.

## Reproduire l'expérience

```powershell
docker compose run --rm --no-deps -T app python -m scripts.benchmark_stage2 --head data/processed/stage2/reranker.json
```

Le jeu généré `dataset.json`, les scores intermédiaires et le rapport JSON
sont dans `data/processed/stage2/`. L'option `--dataset` accepte un jeu annoté
au même format. Constituer les groupes train et test par équipement et manuel,
puis faire relire les jugements de pertinence sur le corpus autorisé.

Ces scores décrivent une expérience sur des exemples fictifs. Il reste à
recueillir et vérifier des exemples issus de manuels et de photographies
autorisés avant de tirer des conclusions pour la maintenance réelle.
