# Démonstration de MaintiDoc

MaintiDoc aide un technicien à interroger un manuel et à préparer une
intervention. La réponse cite le document et la page. La création d'un ticket
attend la décision du technicien.

## Avant l'oral

1. Démarrer le groupe **maintidoc** dans Docker Desktop.
2. Ouvrir http://127.0.0.1:18051 et se connecter avec la valeur
   `web_access_key` du fichier local `data/processed/local-access.json`.
3. Choisir le manuel fictif `maintenance_demo.pdf`. Joindre
   [le panneau MX-10](../examples/mx10-panel.png) et demander
   « Que signifie ce voyant orange ? »
4. Ouvrir les sources et afficher la page 1. Prendre une capture du résultat
   pour pouvoir présenter la preuve si l'inférence prend plusieurs minutes.

## Pendant l'oral

| Moment | Manipulation | Explication |
| --- | --- | --- |
| 1 minute | Sélectionner le PDF et ouvrir la page source | Le RAG retrouve des passages dans le document choisi et les cite |
| 3 minutes | Montrer la photo du MX-10 et la réponse | Qwen-VL relève les détails visibles, BGE-M3 retrouve le texte, CLIP retrouve les figures et Qwen synthétise les passages |
| 1 minute | Afficher le tableau d'évaluation | Les quatre coefficients entraînés combinent le score MiniLM, le rang, le recouvrement lexical et la correspondance de l'identifiant d'équipement |
| 2 minutes | Consulter l'historique du MX-10 et préparer un brouillon | MCP appelle les outils de maintenance, puis LangGraph attend la décision humaine |
| 1 minute | Approuver puis afficher le ticket ouvert | Le service vérifie l'identité et le contenu approuvé. La répétition d'une approbation réutilise le même ticket |

Dans **Interventions et tickets**, choisir `MX-10`, consulter l'historique
puis préparer un ticket de démonstration.
Un exemple d'objet est « Contrôle du voyant STATUS ». La description peut
indiquer « Vérifier le filtre au prochain arrêt autorisé selon le manuel MX-10 ».
Avant de cliquer sur **Approuver et créer**, montrer que le ticket n'apparaît
pas dans les tickets ouverts. Une fois la décision confirmée, afficher
les tickets ouverts pour retrouver son identifiant.

## Variante Telegram

Lorsque le compte Telegram est associé et que le conteneur répond, envoyer
`/start`, `/documents`, puis `/document N` avec le numéro du manuel MX-10.
Envoyer la photo avec la question dans la légende. Consulter l'historique avec
`/history MX-10`. Après la réponse sourcée, envoyer `/create_ticket MX-10`,
relire le brouillon et cliquer sur **Approuver et créer**.
`/tickets MX-10` affiche ensuite les tickets ouverts.
Le Web couvre la démonstration du parcours local si Telegram est indisponible.
[Configuration Telegram](stages3-4.md#telegram)

## Résultats et limites à annoncer

L'expérience sur les extraits de TechManualQA utilise **1 440 paires
d'entraînement et 369 paires de test**. Les poids de MiniLM sont figés.
Sur la variante avec des passages du même manuel, le nDCG@5 est de
**0,940** pour la fusion seule, **0,941** pour MiniLM standard et **0,937**
pour la tête adaptée. La fusion seule est le réglage de démonstration.
Les étiquettes négatives sont construites à partir des données disponibles.
Une validation sur un corpus métier représentatif reste à compléter.
[Protocole et résultats](techmanualqa.md)

Le panneau, le manuel MX-10 et l'historique local sont des données fictives.
Le projet fonctionne en local avec Docker Compose, PostgreSQL et PGVector.
Les résultats des tests, les limites de l'expérience et le temps mesuré de
l'inférence figurent dans le [rapport de validation](validation.md).
[Détail de l'étape 2](preparation-etape2.md)
