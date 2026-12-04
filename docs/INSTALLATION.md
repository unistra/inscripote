# Installer Inscripote avec Docker Compose

Installez Docker et le plugin Docker Compose, puis créez un répertoire pour
l’instance. Munissez-vous de l’URL complète du service de chat,
de sa clé API et de l’identifiant d’un modèle de chat.

## 0. Obtenir l'image

Le compose ci-dessous utilise l'image pré-construite du registry Unistra.
Si vous n'y avez pas accès, construisez-la localement depuis le [dépôt source](https://github.com/unistra/iaat-chatbot/) :

```bash
git clone https://github.com/unistra/iaat-chatbot.git
cd iaat-chatbot
docker build -t chatbot-fastapi:latest .
```

Puis remplacez `image: quay.apps.mgmt.paas.unistra.fr/dnum/chatbot:latest`
par `image: chatbot-fastapi:latest` dans le compose.

## 1. Créer le fichier `.env`

Copiez ce bloc dans `.env` et remplacez les valeurs d’exemple.

```dotenv
API_URL=https://llm.example.org/v1/chat/completions
API_KEY=cle-fournie-par-le-service-llm
MODEL=identifiant-du-modele-de-chat
# MODEL_2=identifiant-du-modele-de-chat-secondaire
# MAX_PROFILES=2

INDEX_TEMPLATE_FILE=index.j2
CHATBOT_ACCESS_KEY=your_anti_bot_key_here
ADMIN_API_TOKEN=jeton-administrateur
CHATBOT_PROXY_URL=http://localhost:8000/api/chat

RAG_MODE=false
```

`CHATBOT_PROXY_URL` est l’adresse à laquelle le navigateur envoie ses messages.
Pour un déploiement distant, utilisez l’URL publique du backend suivie de
`/api/chat`. `ADMIN_API_TOKEN` sert à se connecter à l’administration.
Si `MODEL_2` est omis, le profil 2 utilise le modèle du profil 1.

### Choisir le gabarit de la page publique

- **Page personnalisable.** Avec `INDEX_TEMPLATE_FILE=index.j2`, l’onglet
  **Apparence** dans Streamlit permet de modifier l’en-tête, les textes et le
  pied de page. 
- **Gabarit prêt à l’emploi.** Indiquez le nom du fichier, par exemple
  `INDEX_TEMPLATE_FILE=inscripote_montpellier.j2` ou
  `INDEX_TEMPLATE_FILE=inscripote_toulouse.j2`.L’onglet
  **Apparence** est masqué.

`MAX_PROFILES` fixe le nombre maximal de profils actifs. Sa valeur par défaut
est `2`. Renseignez `MAX_PROFILES=1` pour activer uniquement le profil 1. À partir
de `2`, les profils 1 et 2 sont actifs et les emplacements supplémentaires sont
facultatifs. Réduire cette limite désactive les profils excédentaires au
redémarrage et conserve leurs réglages et leurs corpus.

### Activer le RAG

Remplacez `RAG_MODE=false` par les lignes suivantes et adaptez les valeurs.
`API_BASE` est l’URL de base du service RAG, par exemple la racine de la même
passerelle que le chat. Le backend utilise `API_KEY` pour les deux services.

```dotenv
RAG_MODE=true
API_BASE=https://llm.example.org
RAG_EMBEDDING_MODEL=identifiant-du-modele-embedding
```

Pour définir un modèle de reranking initial, vous pouvez renseigner son identifiant.

```dotenv
RAG_RERANKER_MODEL=identifiant-du-modele-reranking
```

Les variables de modèles initialisent la configuration SQLite. Les choix
enregistrés dans l’administration sont repris au redémarrage. Si vous activez
le RAG sur une instance initialement configurée en mode chat, la première
valeur de `RAG_EMBEDDING_MODEL` remplit le réglage d’embedding encore vide.
Dans **Configuration**, le reranking est initialement désactivé pour chaque
profil. Lorsqu’un modèle est configuré, le bouton **Activer le reranking**
permet de l’activer pour ce profil. Si aucun modèle n’est disponible,
l’administration affiche un message.

### Options de déploiement

- `RAG_DOCS_DIR_2` permet au profil 2 d’avoir son propre corpus RAG. Pour utiliser
  le volume prévu dans le Compose ci-dessous, renseignez
  `RAG_DOCS_DIR_2=/app/documents2` dès la première initialisation. Par défaut,
  le profil 2 partage le corpus du profil 1.
- `CORS_ORIGINS` définit les origines autorisées à appeler le backend depuis
  un navigateur. La valeur par défaut est `*`. Pour limiter l’accès à certains
  sites, indiquez leurs origines séparées par des virgules, par exemple
  `CORS_ORIGINS=https://www.example.org,https://portail.example.org`.

## 2. Créer le fichier `docker-compose.yml`

Utilisez la même image pour le backend et l’administration. Cet exemple publie
les ports `8000` et `8501` sur toutes les interfaces de l’hôte Docker. Si l’accès
passe par un proxy inverse installé sur le même hôte, vous pouvez limiter ces
ports à `127.0.0.1` dans les déclarations `ports`.

```yaml
services:
  chatbot:
    image: quay.apps.mgmt.paas.unistra.fr/dnum/chatbot:latest
    pull_policy: always
    container_name: chatbot
    ports:
      - "8000:8000"
    env_file:
      - .env
    volumes:
      - chatbot_documents:/app/documents
      - chatbot_lancedb:/app/lancedb
      - chatbot_logs:/app/logs
      - chatbot_config:/app/config
      - chatbot_documents2:/app/documents2
    restart: unless-stopped

  streamlit:
    image: quay.apps.mgmt.paas.unistra.fr/dnum/chatbot:latest
    pull_policy: always
    container_name: streamlit
    command: [".venv/bin/streamlit", "run", "streamlit_app.py", "--server.port", "8501", "--server.address", "0.0.0.0"]
    ports:
      - "8501:8501"
    env_file:
      - .env
    environment:
      - FASTAPI_URL=http://chatbot:8000
      - ENVIRONMENT=production
    depends_on:
      - chatbot
    restart: unless-stopped

volumes:
  chatbot_documents:
  chatbot_lancedb:
  chatbot_logs:
  chatbot_config:
  chatbot_documents2: 
```

Gardez les volumes pour conserver les profils, les documents, les index et
les journaux. Utilisez un seul processus backend par volume LanceDB.

## 3. Démarrer et vérifier

```sh
docker compose up -d
docker compose ps
curl --fail http://localhost:8000/health
```

La sonde renvoie `{"status":true}` lorsque le backend répond. Si le démarrage
échoue, consultez `docker compose logs chatbot`. Le backend signale les
paramètres requis manquants au démarrage. Après correction du `.env`, appliquez
la nouvelle configuration avec `docker compose up -d`.

Ouvrez le chatbot sur `http://localhost:8000` et l’administration sur
`http://localhost:8501`. Connectez-vous avec `ADMIN_API_TOKEN`. Envoyez un message
pour vérifier la connexion au service de chat. En mode RAG, ajoutez les documents
dans **Documents**, puis lancez une réindexation et vérifiez son résultat.
