# Démarrer MaintiDoc depuis Docker Desktop

## Les services du groupe MaintiDoc

```mermaid
flowchart TD
    B[Navigateur] --> A[app - Streamlit]
    A --> D[api - FastAPI]
    T[telegram - profil facultatif] --> D
    D --> P[postgres:5432 - PGVector]
    D --> E[embeddings:80 - TEI et BGE-M3]
    D --> O[ollama:11434 - Qwen et Qwen-VL - GPU NVIDIA]
```

Les noms `postgres`, `embeddings` et `ollama` sont des adresses sur le réseau
Compose. Dans un conteneur, `127.0.0.1` désigne ce conteneur lui-même : ce n'est
pas l'adresse des trois autres services.

Les valeurs locales restent disponibles pour le développement Python natif.
Compose transmet au conteneur app `POSTGRES_HOST=postgres`, `POSTGRES_PORT=5432`,
`EMBEDDING_URL=http://embeddings:80/embed` et `OLLAMA_BASE_URL=http://ollama:11434`.

## Première préparation

Cette configuration utilise Docker Desktop avec des conteneurs Linux x86-64,
WSL2 et l'accès au GPU NVIDIA. Elle correspond au PC de développement équipé
d'une RTX 3050 4 Go. Une machine sans GPU NVIDIA doit adapter la réservation
GPU du service Ollama avant de lancer ce fichier Compose.

Depuis le dossier `maintidoc`, créer `.env` depuis `.env.example` s'il n'existe
pas et définir `POSTGRES_PASSWORD`, puis exécuter :

```powershell
docker compose up -d --build
```

L'image app contient son propre environnement Python Linux, installé avec
`uv sync --locked`. Le `.venv` Windows et le fichier `.env` sont exclus de
l'image par `.dockerignore`. Les identifiants PostgreSQL sont transmis au
démarrage, pas intégrés à l'image.

L'image Ollama est construite avec `docker/ollama/Dockerfile` à partir de
l'archive officielle Linux, vérifiée par SHA-256. Elle embarque le moteur
CUDA 12 et le moteur CPU. Les fichiers de modèles restent hors de l'image.
Le premier chargement de Qwen peut prendre environ une minute. L'agent garde
le modèle en mémoire jusqu'à deux minutes entre ses requêtes pour réutiliser
ce chargement. Ollama conserve au plus un modèle actif à la fois.

`docker/start_app.py` attend que les trois services répondent. Il vérifie les
deux modèles Qwen et télécharge seulement ceux qui sont absents avant de
lancer Streamlit. Le premier lancement peut prendre plusieurs minutes.

## Réutiliser les modèles déjà téléchargés sur Windows

Pour éviter une copie ou un nouveau téléchargement, renseigner dans `.env`
le vrai chemin du dossier `models` :

```dotenv
OLLAMA_MODELS_SOURCE=C:/Users/YOUR_USER/.ollama/models
OLLAMA_MODELS_ACCESS=ro
```

Les deux modèles doivent déjà être présents dans ce dossier. Le montage est
en lecture seule ; les identifiants propres au serveur Ollama du conteneur
sont enregistrés séparément dans `ollama_data`. Si un modèle manque, son
téléchargement échouera sur ce montage protégé : l'ajouter avec l'installation
native, ou utiliser le volume Docker par défaut.

Pour utiliser uniquement le stockage Docker et autoriser les téléchargements,
laisser `OLLAMA_MODELS_SOURCE` vide et conserver `OLLAMA_MODELS_ACCESS=rw`.
Les modèles seront conservés dans le volume `ollama_models`.

## Utilisation quotidienne

1. Ouvrir Docker Desktop et attendre le démarrage de son moteur.
2. Dans **Containers**, développer le groupe **maintidoc**.
3. Cliquer sur **Start** pour le groupe entier.
4. Attendre que `app` soit **healthy**.
5. Ouvrir **http://127.0.0.1:8501**.

Pour arrêter le projet, utiliser **Stop** sur le groupe. Aucune politique de
redémarrage automatique n'est ajoutée : le démarrage reste manuel.

## Données et ports

| Élément | Stockage ou adresse |
| --- | --- |
| PostgreSQL existant | Volume `postgres_data`, conservé |
| Modèle BGE | Volume `bge_model_cache`, conservé |
| PDF et résultats | Dossier local `data/`, monté dans `/app/data` |
| Cache CLIP | Volume `clip_model_cache` |
| Identité Ollama du conteneur | Volume `ollama_data` |
| Modèles Qwen | Volume `ollama_models` ou dossier local configuré |
| Interface web | `127.0.0.1:8501` |
| PostgreSQL depuis Windows | `127.0.0.1:5433` |
| TEI depuis Windows | `127.0.0.1:8080` |
| Ollama Docker depuis Windows | `127.0.0.1:11435` |

Le port 11435 permet de conserver l'Ollama natif sur 11434 sans conflit.
L'application Docker utilise directement `ollama:11434` et ne dépend pas du
serveur natif. Une ancienne application Streamlit native doit être arrêtée
pour libérer le port 8501.

Les anciens PDF indexés manuellement peuvent être placés dans `data/uploads/`
avec leur nom d'origine pour conserver leur téléchargement et leur aperçu.
Les anciens chemins absolus Windows dans les artefacts d'indexation peuvent
déclencher un nouveau calcul lors d'une reprise sous Linux ; le manifeste
revérifie les entrées avant de les réutiliser.

## Vérifications et mises à jour

```powershell
docker compose ps
docker compose logs --tail 40 app
docker compose exec app python -X utf8 -m unittest discover -s tests -v
docker compose exec app python -X utf8 -m scripts.check_database
```

Après une modification du code Python ou des dépendances, reconstruire l'image
une fois avec `docker compose up -d --build app`. Le bouton Start relance les
images existantes ; il ne reconstruit pas le code automatiquement.

Un arrêt conserve les données. `docker compose down -v`, en revanche, supprime
les volumes : cette commande n'est pas nécessaire pour démarrer ou arrêter
l'application.

Références : [distribution Ollama v0.40.16](https://github.com/ollama/ollama/releases/tag/v0.40.16),
[GPU dans Docker Desktop](https://docs.docker.com/desktop/features/gpu/),
[GPU dans Compose](https://docs.docker.com/compose/how-tos/gpu-support/),
[uv dans Docker](https://docs.astral.sh/uv/guides/integration/docker/).
## Mémoire du modèle et délai de réponse

Le client Web connecté et le bot Telegram appellent la même API. Celle-ci
conserve le modèle textuel en mémoire pendant deux minutes via
`MAINTIDOC_AGENT_KEEP_ALIVE`. Les appels successifs de l'agent réutilisent ainsi
le modèle chargé.

Pour une carte graphique avec peu de mémoire, le fichier `.env` peut définir
`MAINTIDOC_OLLAMA_KV_CACHE_TYPE=q8_0` avec
`MAINTIDOC_OLLAMA_FLASH_ATTENTION=1`. Ollama utilise alors moins de mémoire pour
le contexte. Le réglage par défaut du cache est `f16`.
[Réglages Ollama](https://docs.ollama.com/faq#how-can-i-set-the-quantization-type-for-the-kv-cache)
