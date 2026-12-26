# Utilisation intégrée de MaintiDoc

## Démarrage local

La démonstration utilise PostgreSQL/PGVector, TEI BGE-M3 et Ollama dans Docker.
La base documentaire conserve le choix PGVector du premier cahier des charges.
Le PC de démonstration possède une carte NVIDIA. Le service Ollama réserve cette carte.

Copier `.env.example` dans `.env` et renseigner `POSTGRES_PASSWORD`.
Préparer au moins un PDF avec l'interface de démonstration.
Créer ensuite l'identité locale et démarrer l'application sécurisée.

```powershell
uv run python -m scripts.configure_access
docker compose up -d --build
```

L'interface est disponible sur http://127.0.0.1:8501.
La clé de connexion est dans `data/processed/local-access.json`, exclu de Git.
L'API locale est disponible sur http://127.0.0.1:8000/docs.
Si le port 8080 est occupé, renseigner `MAINTIDOC_EMBEDDING_PORT=18080` dans `.env`.
Les ports Web et API se configurent avec `MAINTIDOC_WEB_PORT` et
`MAINTIDOC_API_PORT`. Les URL de connexion utilisent les ports choisis.
Un administrateur peut importer de nouveaux PDF en mode local de préparation,
avec `MAINTIDOC_SECURE_WEB=0`, puis associer leurs identifiants exacts aux comptes.
Le mode connecté filtre les documents côté serveur.

## Historique et validation humaine

Dans la barre latérale, ouvrir **Interventions et tickets**, choisir l'équipement
et consulter son historique. Les interventions MX-10 et CP-20 sont simulées.
Renseigner l'objet et la description, puis sélectionner **Préparer le brouillon**.
Vérifier le contenu affiché et sélectionner **Approuver et créer** ou **Annuler**.
Le brouillon appartient au compte qui l'a préparé.

```mermaid
flowchart TD
    UI[Streamlit ou Telegram] --> API[FastAPI et identité]
    API --> READ[Historique et tickets via MCP]
    API --> DRAFT[Brouillon enregistré dans SQLite]
    DRAFT --> WAIT[LangGraph interrupt]
    WAIT --> REVIEW[Relecture et décision humaine]
    REVIEW -->|Annuler| CANCEL[Brouillon annulé]
    REVIEW -->|Approuver| AUTH[Permission et signature du contenu]
    AUTH --> MCP[create_ticket via MCP]
    MCP --> DB[Transaction et ticket unique]
```

Le serveur MCP est un processus local lancé par le backend avec l'identité
authentifiée, indépendante du texte généré. L'approbation utilise une signature
HMAC du compte, du brouillon, du contenu exact et d'une expiration de deux minutes.
La transaction SQLite empêche une approbation concurrente de créer deux tickets.
Les brouillons, annulations et tickets persistent sur disque. Après redémarrage,
le graphe est reconstruit depuis le brouillon immuable et atteint de nouveau
l'interruption avant de reprendre la décision. L'historique conversationnel du
chat reste en session et les photographies restent temporaires.

## Telegram

Créer un bot avec BotFather et placer son jeton dans `TELEGRAM_BOT_TOKEN` de `.env`.
Associer le compte Telegram à l'opérateur local existant. Remplacer le numéro
de l'exemple par l'identifiant Telegram numérique du technicien. La commande
conserve sa clé Web et ses permissions. La clé interne `MAINTIDOC_BOT_API_KEY`
relie le bot à l'API.

```powershell
uv run python -m scripts.configure_access --link-operator technicien-local --telegram-id 123456789
docker compose --profile telegram up -d telegram
```

Le bot fonctionne en conversation privée et utilise le long polling.
La machine doit rester connectée à Internet. Utiliser successivement
`/start`, `/documents`, `/document 1`, puis envoyer une photo et une légende.
Les commandes `/ask`, `/analyze`, `/history MX-10`, `/tickets MX-10`,
`/create_ticket MX-10 | objet | description`, `/approve identifiant` et
`/cancel identifiant` sont disponibles. Après une réponse sourcée,
`/create_ticket MX-10` prépare un brouillon depuis cette réponse.
`/approve` affiche le contenu exact avec les boutons de décision.

L'envoi des photographies via Telegram les transmet à ce service externe.
La configuration d'un bot réel et son essai réseau nécessitent le jeton du
propriétaire et l'identifiant du technicien.

## Vérification

```powershell
docker compose run --rm --no-deps -T app python -m unittest discover -s tests
docker compose run --rm --no-deps -T app python -m scripts.evaluate_access
```

Les tests d'intégration exécutent réellement le graphe, les échanges MCP,
la persistance SQLite et les contrôles d'approbation. Le test Telegram injecte
des mises à jour aiogram et simule le transport réseau.
Les 150 scénarios de `evaluate_access` couvrent dix identités, les documents,
les comptes Telegram, les brouillons et le transport des citations.
La génération du modèle y est remplacée par une réponse de test.
Les mesures obtenues concernent ces contrôles locaux.
L'évaluation documentaire réelle utilise `scripts/evaluate.py`.

Le mode Docker Compose expose les interfaces sur la boucle locale.
Un hébergement public demande une terminaison TLS, une gestion des secrets et
des sauvegardes des volumes et du répertoire `data` adaptés à l'hébergeur choisi.

## Références techniques

Le client et le serveur emploient le SDK MCP Python 1.x, transport stdio.
[SDK MCP](https://github.com/modelcontextprotocol/python-sdk/tree/v1.x)

La suspension et la reprise utilisent les interruptions LangGraph.
[Documentation LangGraph](https://docs.langchain.com/oss/python/langgraph/interrupts)

Le bot utilise aiogram et le protocole Telegram Bot API.
[Telegram Bot API](https://core.telegram.org/bots/api)
