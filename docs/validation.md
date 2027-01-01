# Résultats et périmètre de validation

Les échanges API, MCP et SQLite ont été exécutés localement dans Docker.
La suite complète comporte 40 tests réussis dans Docker.
Les tests d'approbation couvrent la relecture du brouillon, le refus d'une autre
identité, l'annulation, la signature du contenu exact, l'expiration et huit
tentatives concurrentes aboutissant au même ticket.

Le client Telegram est vérifié avec des mises à jour injectées dans aiogram.
Le téléchargement de la photographie et les appels Telegram sont simulés.
Le test vérifie la question envoyée à FastAPI, les références retournées, la
préparation du brouillon et l'approbation par son bouton.
L'essai réseau avec BotFather et un compte de technicien reste à réaliser
avec le jeton et l'identifiant fournis par le propriétaire.

L'évaluation locale d'accès comprend 150 scénarios sur dix identités.
Les 150 passent, dont dix scénarios vérifiant le transport des citations.
La génération y utilise une réponse de test. Lors de cette exécution,
la médiane est de 6,58 ms et le percentile 95 de 16,81 ms.
Ces temps concernent les contrôles API et les réponses simulées.
Le script `scripts/evaluate_access.py` permet de reproduire les mesures.
Le pipeline GitHub Actions exécute les tests et ces scénarios à chaque push.

Le benchmark TechManualQA utilise 1 440 paires d'entraînement dérivées
d'extraits audités et 369 paires de test provenant de quatre autres manuels.
La fusion et la tête adaptée obtiennent chacune 1,000 en nDCG@5 et MRR@10.
Les négatifs issus d'autres manuels rendent la tâche facile.
Une variante avec 158 candidats du même manuel au test donne un nDCG@5 de
0,9400 pour la fusion seule, 0,9410 pour MiniLM standard et 0,9368 pour la
tête adaptée. Dans cette variante, l'adaptation est derrière les deux
références. Les labels des candidats restent à vérifier sur le corpus métier.
Le rapport détaillé précise l'audit, les références et les limites.
[Rapport d'adaptation](techmanualqa.md)

La validation pédagogique finale demande encore un corpus métier autorisé
couvrant les familles d'équipements retenues et une évaluation représentative
des questions, photographies et négatifs difficiles. Le manuel MX-10 et
l'historique d'interventions sont des données de démonstration fictives.
La version intégrée conserve PGVector, conformément au premier énoncé et
au travail déjà effectué. La feuille de route complémentaire mentionne Qdrant.
L'API FastAPI et les autres livrables s'appuient sur l'index PGVector existant.

Le déploiement validé est local avec Docker Compose et GPU NVIDIA.
L'essai photographique réel via l'API a retourné HTTP 200 en 361,6 secondes.
La réponse associe STATUS orange à l'inspection du filtre et cite la page 1
du manuel fictif MX-10. Un premier essai avait dépassé le délai du client.
Le délai des clients connectés a été porté à 660 secondes pour couvrir les
deux appels successifs aux modèles et la recherche visuelle. Un test vérifie
le retour HTTP 503 et la libération du verrou lorsque l'inférence expire.
Cette mesure sur une seule photographie ne constitue pas un profil de charge.
Le 1er janvier 2027, un nouvel essai via l'API a retrouvé l'inspection du
filtre et cité la page 1 en 116,8 secondes. Une image uniforme a suscité une
demande de photo plus nette et la consultation de l'historique MX-10 a répondu
via MCP. Les 40 tests Docker et les 150 scénarios d'accès ont repassé.
Le conteneur Telegram a confirmé l'identité du bot auprès de l'API Telegram.
Le test depuis le compte du technicien reste à réaliser.
Les ports hôtes Web, API et embeddings sont configurables dans `.env`.
Sur le PC de démonstration, les ports libres choisis sont respectivement
18051, 18000 et 18080. Les valeurs usuelles de l'exemple sont 8501, 8000 et 8080.
