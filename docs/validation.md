# Résultats et périmètre de validation

Les échanges API, MCP et SQLite ont été exécutés localement dans Docker.
La suite complète comporte 40 tests réussis dans Docker.
Les tests d'approbation couvrent la relecture du brouillon, le refus d'une autre
identité, l'annulation, la signature du contenu exact, l'expiration et huit
tentatives concurrentes aboutissant au même ticket.

Les tests automatisés du client Telegram injectent des mises à jour dans
aiogram et simulent le téléchargement de la photo et les appels Telegram.
Ils vérifient la question envoyée à FastAPI, les références retournées,
la préparation du brouillon et l'approbation par son bouton.

Le 1er janvier 2027, le compte du technicien a été associé au bot réel.
Dans Telegram, le bot a répondu à `/start` et `/history MX-10` a affiché
deux interventions, INT-104 et INT-127. Après réception de la photo du panneau
MX-10, le bot a répondu que le voyant orange signalait une inspection du
filtre et a cité la page 1 de `maintenance_demo.pdf`.
La commande `/create_ticket MX-10` a ensuite affiché un brouillon avec
ces références. Après l'approbation dans Telegram, le bot a confirmé la
création et la consultation des tickets ouverts via MCP a retrouvé le ticket.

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

Un pilote métier couvre désormais deux familles d'équipements avec quatre
publications DOE, 800 paires d'entraînement et 288 paires de test. La comparaison
est exécutée avec des documents séparés. L'évaluation pédagogique complète
demande encore une relecture indépendante des candidats et une validation
sur des questions et des photos représentatives. Le manuel MX-10 et
l'historique d'interventions sont des données de démonstration fictives.
[Corpus pilote et résultats](corpus-metier.md)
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
via MCP. Les 40 tests Docker et les 150 scénarios d'accès ont de nouveau réussi.

Sur ce PC, l'API garde désormais le modèle textuel chargé entre les appels
de l'agent. Avec le cache Ollama `q8_0`, un essai du 2 janvier a retourné la
réponse texte citant la page 1 en 39,4 secondes à froid et en 6,5 secondes
lors d'une répétition avec le même modèle déjà chargé. L'essai photo suivant
a retrouvé l'inspection du filtre avec la page 1 en 92,8 secondes.
Ces temps correspondent à un poste et à une question de démonstration.

Les ports hôtes Web, API et embeddings sont configurables dans `.env`.
Sur le PC de démonstration, les ports libres choisis sont respectivement
18051, 18000 et 18080. Les valeurs usuelles de l'exemple sont 8501, 8000 et 8080.
