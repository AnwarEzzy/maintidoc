# Préparer la démonstration de l'étape 2

## Ouvrir le projet

Sur ce PC, ouvrir Docker Desktop, puis le groupe **maintidoc** dans
**Containers** et utiliser **Start**. Attendre le démarrage de **postgres**,
**embeddings**, **ollama**, **app** et **api**.
L'adresse locale est http://127.0.0.1:18051.
La clé demandée à la connexion est la valeur `web_access_key` du fichier
`data/processed/local-access.json`, exclu de Git.
Le modèle Qwen est servi par le conteneur Ollama.

La commande équivalente, depuis le répertoire du dépôt, est
`docker compose up -d --wait --wait-timeout 180`.
Les ports de ce PC sont personnalisés pour cohabiter avec les autres projets.

## Ce qui arrive à une question avec photographie

```mermaid
flowchart TD
    A[Photo et question dans Streamlit] --> B[FastAPI vérifie le compte et le PDF autorisé]
    B --> C[Validation et normalisation de la photographie]
    C --> D[Qwen3-VL observe les détails visibles]
    D --> E{Le détail demandé est-il identifiable ?}
    E -->|Ambigu| F[Demande de précision]
    E -->|Oui| G[Question enrichie avec les observations]
    G --> H[BGE-M3 cherche les passages dans PGVector]
    C --> I[CLIP cherche les visuels proches dans le PDF]
    G --> J[CLIP multilingue reclasse les visuels candidats]
    H --> K[Fusion des classements et passages des pages visuelles]
    I --> K
    J --> K
    K --> L[Classement configuré et sélection de cinq sources au maximum]
    L --> M[Qwen génère une réponse structurée depuis les extraits]
    M --> N[Pydantic et vérification des identifiants de citation]
    N --> O[Réponse, références et pages originales]
```

La question est le texte de l'utilisateur. La photographie apporte des indices
visibles comme STATUS et une couleur. Les passages du PDF apportent la
signification technique du voyant.

## Les composants à comprendre

| Composant | Rôle dans le projet |
| --- | --- |
| Qwen3-VL 2B | Observer la photo, relever les libellés et signaler une ambiguïté |
| CLIP | Transformer images et texte en vecteurs comparables pour retrouver des visuels |
| CLIP multilingue | Utiliser une question française ou anglaise pour classer les visuels candidats |
| BGE-M3 | Transformer les questions et les passages textuels en vecteurs de 1 024 nombres |
| PGVector | Conserver les vecteurs avec les références du document et des pages |
| Qwen3 4B Instruct | Rédiger la réponse depuis la question et les extraits retrouvés |
| Pydantic | Vérifier la structure, les champs et les valeurs des réponses JSON |
| MiniLM | Donner un score à une paire question-passage pour un reclassement optionnel |
| Ollama | Exécuter les modèles Qwen et exposer leur API locale |

Les embeddings visuels du premier index utilisent CLIP ViT-B/32 LAION en
512 dimensions. La recherche multilingue emploie un encodeur de texte aligné
sur OpenAI CLIP et recalcule les vecteurs des visuels candidats avec
l'encodeur d'image correspondant. L'alignement des deux encodeurs permet
leur comparaison. Les scores BGE-M3 et CLIP sont fusionnés par leurs rangs.

Le retriever trouve des candidats dans l'index. Le reranker examine ensuite
les paires question-passage afin de modifier leur ordre. L'objectif de cette
seconde opération est de mieux choisir le contexte transmis au générateur.

## Comprendre l'adaptation effectuée

Le modèle `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` fournit un score initial.
L'entraînement réalisé apprend une tête linéaire avec quatre coefficients.
Ses entrées sont le score MiniLM, le rang de recherche, le recouvrement lexical
et la correspondance des identifiants d'équipement.
Les poids du backbone MiniLM restent figés. Les modèles Qwen sont utilisés
en inférence. Présenter précisément ce travail comme une adaptation supervisée
de la tête de classement.

L'expérience TechManualQA utilise 160 questions d'entraînement, chacune avec
neuf passages, soit 1 440 paires. Le test utilise 41 questions et 369 paires.
Quatre autres manuels sont réservés au test. Les extraits positifs proviennent
du sous-ensemble audité par les deux annotateurs de la publication. Les huit
négatifs par question sont dérivés d'autres manuels du même groupe.
L'expérience est en anglais. Les modèles d'encodage et de classement sont
multilingues.

| Classement testé | nDCG@5 | MRR@10 |
| --- | ---: | ---: |
| Fusion seule | 1,0000 | 1,0000 |
| MiniLM standard | 0,9730 | 0,9634 |
| MiniLM avec tête adaptée | 1,0000 | 1,0000 |

Le nDCG@5 évalue la qualité de l'ordre des cinq premiers passages.
Le MRR@10 utilise l'inverse du rang du premier passage pertinent parmi les
dix premiers. Une première bonne réponse au rang 1 donne 1 et au rang 2 donne
0,5. Les neuf candidats de cette expérience limitent effectivement l'évaluation
à neuf positions.

Ces scores concernent la recherche sur un jeu facile avec des négatifs d'autres
manuels. Ils demandent une confirmation sur le corpus métier et des négatifs
plus difficiles. Les trois configurations sont disponibles. La configuration
de démonstration conserve la fusion seule, qui obtient déjà le meilleur score.
Les détails reproductibles sont dans [le rapport TechManualQA](techmanualqa.md).

## Démonstration à réaliser devant le professeur

1. Se connecter et choisir `maintenance_demo.pdf`.
2. Joindre `examples/mx10-panel.png` dans le chat.
3. Demander « Que signifie ce voyant orange ? ».
4. Ouvrir les sources de la réponse et afficher la page originale.
5. Montrer la correspondance entre STATUS orange et l'inspection du filtre
   dans le manuel de démonstration.
6. Présenter ensuite le rapport de classement et expliquer les trois lignes
   du tableau.

Le panneau et le manuel MX-10 sont fictifs. La page 1 explique le voyant et
la page 2 illustre le panneau. Le dernier essai photographique mesuré a pris
environ six minutes sur le PC local. Préparer cet essai avant la présentation
et conserver la réponse affichée avec ses sources.
Les demandes de précision se testent avec une photo illisible ou un détail
hors cadre. Une image presque uniforme déclenche aussi un contrôle local.

## Montrer séparément l'étape 3

Dans **Interventions et tickets**, choisir MX-10 et consulter l'historique.
Préparer un brouillon en renseignant un objet et une description.
Relire le contenu affiché, puis approuver ou annuler.
Un ticket est enregistré uniquement après l'approbation explicite.

LangGraph organise la suspension et la reprise du workflow.
MCP transporte les appels aux outils de maintenance.
FastAPI vérifie l'identité et les autorisations, et le serveur MCP les contrôle
également. Les tickets et les décisions persistent dans SQLite. L'historique
des interventions est simulé.

## Retrouver l'implémentation

| Fichier | Ce qu'il faut y repérer |
| --- | --- |
| `scripts/photo.py` | Contrôles de la photo, prompt d'observation, schéma Pydantic |
| `scripts/photo_rag.py` | Recherches, fusion, classement et génération sourcée |
| `scripts/multilingual_clip.py` | Encodeurs texte et image compatibles |
| `scripts/reranker.py` | Score MiniLM et application des quatre poids appris |
| `scripts/benchmark_stage2.py` | Entraînement de la tête et calcul des métriques |
| `models/techmanualqa-reranker.json` | Poids appris et empreinte du jeu de données |
| `scripts/maintenance_flow.py` | Graphe LangGraph et interruption humaine |
| `scripts/maintenance_mcp.py` | Outils d'historique, tickets ouverts et création |

## Expliquer le projet en une minute

« MaintiDoc aide un technicien à interroger un manuel depuis une question et une
photographie. Qwen-VL relève les détails visibles. Les recherches textuelles et
visuelles retrouvent les passages et les figures du PDF. Nous fusionnons les
classements, puis transmettons les sources retenues à Qwen pour produire une
réponse avec des références vérifiables. Nous avons comparé trois configurations
de classement et entraîné une tête supervisée sur des extraits audités.
La validation métier du corpus reste à compléter. L'étape suivante déjà
implémentée consulte un historique via MCP et soumet la création d'un ticket à
une approbation humaine dans LangGraph. »
