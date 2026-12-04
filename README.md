# Inscripote

![Capture d'écran du Chatbot](screenshot.png)

Ce projet est le backend sécurisé en FastAPI (Python) du projet de chatbot Inscripote. Il sert de proxy pour protéger la clé API et pour servir les pages HTML qui intègrent le chatbot.

Le frontend du chatbot (composant popup) est maintenant dans un [projet séparé](https://github.com/unistra/iaat-chatbot/) et est distribué via NPM.

## Fonctionnalités

-   **Backend Proxy Sécurisé :** Un serveur FastAPI qui gère les appels à l'API externe, protégeant ainsi la clé API de toute exposition côté client.
-   **Communication avec une API de Chatbot :** Intégration avec un modèle de langage externe (configurable via le backend).
-   **Gestion de l'Historique :** La conversation est conservée pendant la session.
-   **Rendu Markdown :** Les réponses de l'assistant sont formatées à partir de Markdown pour être rendues côté client.
-   **Administration RAG :** Routes admin protégées par token (`ADMIN_API_TOKEN`) pour la gestion des documents (CRUD) et la réindexation manuelle de l'index LanceDB.
-   **Interface d'administration (Streamlit) :** Application web séparée (port 8501) pour la gestion des documents RAG, la réindexation et le téléchargement des logs de conversation.

## Utilisation

### 1. Prérequis

-   Python 3.13+
-   [uv](https://docs.astral.sh/uv/) (gestionnaire de paquets et d'environnements)

### 2. Installation

1.  **Cloner le dépôt** (si ce n'est pas déjà fait).

2.  **Configurer les variables d'environnement :**
    -   Copiez le fichier `.env.example` vers un nouveau fichier nommé `.env` à la racine du projet :
        ```bash
        cp .env.example .env
        ```
    -   Ouvrez le fichier `.env` et remplacez les valeurs par défaut. Les variables requises sont : `API_KEY`, `API_URL`, `MODEL`, `CHATBOT_ACCESS_KEY`, `ADMIN_API_TOKEN`. En mode RAG (`RAG_MODE=true`) : `API_BASE` et `RAG_EMBEDDING_MODEL` sont aussi requises. Toutes les variables et leurs défauts sont documentés dans [`.env.example`](.env.example).
    -   **IMPORTANT :** Le fichier `.env` est ignoré par Git pour des raisons de sécurité. Ne le partagez jamais et ne le commitez jamais.

3.  **Installer les dépendances Python (avec uv) :**
    -   Les dépendances sont déclarées dans `pyproject.toml` et verrouillées dans `uv.lock`. Créez l'environnement virtuel et installez tout d'un coup :
        ```bash
        uv sync
        ```
    -   `uv sync` crée `.venv` et installe les dépendances de runtime **et** du groupe `dev` (pytest, ruff, ty, …).

### 3. Lancement

#### Interface d'administration (Streamlit)

L'interface d'administration est une application Streamlit séparée qui consomme les routes FastAPI. Elle permet de gérer les documents RAG, de déclencher des réindexations et de télécharger les logs de conversation.

1.  **Démarrer le backend FastAPI** (voir ci-dessous).

2.  **Démarrer Streamlit :**
    ```bash
    uv run streamlit run streamlit_app.py
    ```
    L'interface sera accessible à `http://localhost:8501`.

3.  **Se connecter :** saisir le code d'accès administrateur (`ADMIN_API_TOKEN`).

**Pages disponibles :**
-   **Logs** : liste des fichiers CSV de conversation, téléchargement.
-   **Documents RAG** : profils actifs retournés par le backend, corpus propres ou partagés, gestion documentaire et réindexation manuelle. Chaque profil peut sélectionner un corpus propre ou partagé et administrer son corpus propre indépendamment du chat, en le créant vide ou par copie documentaire. Les corpus sont identifiés dans l’interface par le nom de leur profil propriétaire. Les corpus partagés restent en lecture seule. Cette page est masquée lorsque le backend désactive le RAG.
-   **Configuration** : les cartes sont numérotées « Profil N » selon leur position, avec un nom librement modifiable, leur modèle et, en mode RAG, leur prompt système. Les prompts masqués restent enregistrés. Les places libres (`MAX_PROFILES`) sont indiquées par « Profil N — Disponible » et permettent d'activer un profil inactif enregistré ou de créer un profil en une seule transaction. La création par copie est proposée uniquement en mode RAG et conserve la référence au corpus source ; son nom initial est « Profil N » selon la position de destination. **Enregistrer** est actif uniquement si des champs visibles ont changé et sont valides. Les noms sont uniques, y compris parmi les profils inactifs, sans distinction de casse ou d’espaces superflus. Le nom, le modèle et le prompt sont transmis pendant la saisie ; le prompt utilise Streamlit Components v2 pour préserver le curseur et les brouillons indépendants. Un profil actif reste modifiable, mais ne peut être ni désactivé ni remplacé depuis cette page. Les associations entre positions et profils persistent dans SQLite. **Recharger les valeurs enregistrées** abandonne les brouillons.
-   **Chatbot** : profils actifs, questions/réponses via `/api/chat` en mode JSON, avec des brouillons et historiques de session distincts par ID et un bouton **Nouvelle conversation**. Streamlit doit recevoir le `CHATBOT_ACCESS_KEY` correspondant à son backend, en plus de la connexion administrateur. Les échanges suivent la journalisation habituelle du backend.

Dans **Documents RAG**, « Tous les documents » affiche tous les fichiers, « Documents sans dossier » uniquement les fichiers sans sous-dossier, et chaque dossier conserve la consultation de ses descendants. Les ajouts multiples utilisent le dossier sélectionné ; depuis « Tous les documents » ou « Documents sans dossier », ils sont placés à la racine. La fenêtre d’ajout indique la destination ; les dossiers se créent dans la zone **Dossiers**.

Dans **Configuration**, le choix du modèle propose « Saisir un modèle manuellement » par défaut, puis « Choisir parmi les modèles disponibles ». Un seul champ est affiché à la fois ; les bascules conservent le brouillon du profil. Le backend utilise `API_URL` et `API_KEY` pour interroger `model/info`, puis `models` en repli ; il ne renvoie que les noms. Les métadonnées permettent de retenir les modèles de chat et les modèles de génération identifiés sans mode. Si le catalogue OpenAI de repli ne précise aucun mode, ses noms sont proposés sans classification. Le catalogue est conservé 60 secondes par session, y compris en cas d’indisponibilité. Choisir un modèle modifie seulement le brouillon du profil ; la sauvegarde reste explicite, et la saisie libre demeure disponible si le Gateway échoue ou si le modèle enregistré est absent.

*Note :* La variable `RAG_MAX_UPLOAD_SIZE_MB` (défaut : 10) contrôle la taille maximale des fichiers uploadés, à la fois côté backend (FastAPI) et côté frontend (Streamlit). Si vous la modifiez dans `.env`, mettez à jour également `maxUploadSize` dans `.streamlit/config.toml`.

#### Avec Docker Compose (recommandé)

1.  Copiez `.env.example` vers `.env` et configurez les variables nécessaires.

2.  Lancez les conteneurs :
    ```bash
    docker compose up -d
    ```

    Le fichier `docker-compose.yml` définit **deux services** :

    | Service | Port | Rôle |
    |---|---|---|
    | `chatbot` | 8000 | Backend FastAPI |
    | `streamlit` | 8501 | Interface d'administration |

    - Backend : `http://localhost:8000`
    - Administration : `http://localhost:8501`

    Pour arrêter : `docker compose down`

    *Note :* Les données sont persistées dans des volumes Docker nommés : `chatbot_documents`, `chatbot_documents2`, `chatbot_lancedb`, `chatbot_logs`, `chatbot_config`.

    Le service Streamlit reçoit `ENVIRONMENT=production` et `FASTAPI_URL` pointant vers le backend. La variable `ENVIRONMENT=test` (à définir dans `.env` ou `environment`) active un avertissement « Instance de TEST » et un suffixe « — Test » dans les titres de l'interface.

    Le volume `chatbot_config` monte le répertoire `/app/config`, y compris les éventuels fichiers auxiliaires SQLite. Le chemin par défaut `CONFIG_DB_PATH=config/config.sqlite3` correspond à `/app/config/config.sqlite3`. Un chemin personnalisé doit rester dans ce répertoire, sinon il faut adapter le montage. Les valeurs d'environnement initialisent uniquement une nouvelle base ; une base existante conserve les valeurs enregistrées.

    Compose préfixe les noms de volumes par le nom du projet : chaque déploiement doit conserver son nom de projet pour retrouver ses données et utiliser un nom distinct pour une configuration indépendante. Si une base existe déjà dans un conteneur sans volume, la sauvegarder et la transférer dans le nouveau volume avant de recréer le conteneur ; ce montage ne réalise pas de migration automatique.

#### Avec Docker (sans Compose)

1.  **Construire l'image Docker :**
    ```bash
    docker build -t chatbot-fastapi .
    ```

2.  **Exécuter le conteneur Docker :**
    ```bash
    docker run -p 8000:8000 --env-file .env \
      --mount source=chatbot_documents,target=/app/documents \
      --mount source=chatbot_documents2,target=/app/documents2 \
      --mount source=chatbot_lancedb,target=/app/lancedb \
      --mount source=chatbot_logs,target=/app/logs \
      --mount source=chatbot_config,target=/app/config \
      chatbot-fastapi
    ```
    Le conteneur démarrera et l'application sera accessible à `http://localhost:8000`.

    *Note :* Le fichier `.env` sera utilisé pour passer les variables d'environnement au conteneur. Assurez-vous qu'il est correctement configuré.

    Conservez ces cinq volumes lors de la recréation du conteneur. Le volume `chatbot_documents2` correspond au corpus du profil 2 (`RAG_DOCS_DIR_2`).

#### Sans Docker

1.  **Démarrez le serveur backend :**
    ```bash
    uv run uvicorn main:app --reload
    ```
    Le serveur sera accessible à l'adresse `http://127.0.0.1:8000`.

2.  **Ouvrez votre navigateur** et allez à l'adresse [http://127.0.0.1:8000](http://127.0.0.1:8000). Une page de démonstration du chatbot est disponible.

### 4. Intégration dans un autre site web

Pour intégrer le chatbot dans une autre page HTML, suivez ces étapes. Le composant frontend est distribué via `npm` et peut être chargé via unpkg.

1.  **Inclure les fichiers CSS et JS dans votre page HTML :**
    Dans la section `<head>` de votre page HTML, incluez le fichier CSS. Vous pouvez aussi optionnellement précharger les polices pour de meilleures performances :

    ```html
    <link rel="stylesheet" href="https://unpkg.com/@iaat/chatbot@1.0.5/dist/css/chatbot.min.css">

    <!-- Optionnel : Précharger les polices pour de meilleures performances -->
    <!-- Adaptez les chemins si nécessaire -->
    <link rel="preload" href="/chemin/vers/vos/polices/UnistraA-Regular.ttf" as="font" type="font/ttf" crossorigin>
    <link rel="preload" href="/chemin/vers/vos/polices/UnistraA-Bold.ttf" as="font" type="font/ttf" crossorigin>
    <link rel="preload" href="/chemin/vers/vos/polices/UnistraA-Italic.ttf" as="font" type="font/ttf" crossorigin>
    <link rel="preload" href="/chemin/vers/vos/polices/UnistraA-BoldItalic.ttf" as="font" type="font/ttf" crossorigin>
    ```

    Juste avant la balise de fermeture `</body>`, incluez le fichier JavaScript :

    ```html
    <!-- Votre script Chatbot -->
    <script src="https://unpkg.com/@iaat/chatbot@1.0.5/dist/js/chatbot.min.js"></script>
    ```
    *Note: vous pouvez changer la version `1.0.5` par la version que vous souhaitez utiliser.*

2.  **Personnalisation du style (CSS) :**
    Vous pouvez personnaliser l'apparence du chatbot en surchargeant des variables CSS.

    **a. Changer la police :**

    Pour utiliser une police personnalisée, vous devez d'abord la déclarer avec `@font-face` (si ce n'est pas une police système) :

    ```css
    @font-face {
      font-family: 'VotrePolice';
      src: url('/chemin/vers/votre/police.ttf') format('truetype');
      /* ... */
    }
    ```

    Ensuite, vous devez surcharger la variable CSS `--font-family`.

    **b. Personnaliser les couleurs et autres styles :**

    Voici la liste de toutes les variables CSS que vous pouvez surcharger pour adapter le style du chatbot à votre site. Il suffit de les redéfinir dans votre propre feuille de style :

    ```css
    :root {
      --primary-color: #0073aa;
      --primary-color-hover: #005a8c;
      --user-message-bg: #e1f5fe;
      --bot-message-bg: #f1f1f1;
      --background-color: #ffffff;
      --text-color: #333;
      --border-color: #ccc;
      --font-family: 'UnistraA', Arial, sans-serif;
      --base-font-size: 1.30rem;
      --border-radius-main: 15px;
      --border-radius-message: 18px;
      --shadow-popup: 0 5px 15px rgba(0,0,0,0.3);
      --shadow-toggle: 0 4px 8px rgba(0,0,0,0.2);
    }
    ```

3.  **Ajouter la structure HTML du chatbot :**
    Insérez cette structure HTML à l'endroit où vous souhaitez que le chatbot apparaisse dans votre page. L'ID `iaat-chatbot` est crucial.

    ```html
    <div id="iaat-chatbot">
      <button class="cb-chat-toggle" aria-label="Ouvrir le chat">💬</button>
      <div class="cb-chat-popup">
        <header class="cb-chat-header">
          <span>🤖 Inscripote</span>
          <div class="cb-chat-header-buttons">
            <button class="cb-clear-chat" aria-label="Effacer la conversation">⟳</button>
            <button class="cb-close-chat" aria-label="Fermer le chat">×</button>
          </div>
        </header>
        <main class="cb-chat-messages"></main>
        <form class="cb-chat-form">
          <textarea class="cb-chat-input" rows="2" placeholder="Pose une question..." aria-label="Votre message"></textarea>
          <button type="submit" class="cb-chat-send-button" aria-label="Envoyer le message">➤</button>
        </form>
      </div>
    </div>
    ```

4.  **Instancier le Chatbot avec les options de configuration :**
    Après avoir inclus tous les scripts et la structure HTML, instanciez la classe `IaatChatbot`. Il est **fortement recommandé** de passer les options de configuration directement au constructeur.

    ```html
    <script>
      document.addEventListener('DOMContentLoaded', () => {
        const myChatbot = new IaatChatbot('iaat-chatbot', {
          proxyUrl: "http://127.0.0.1:8000/api/chat", // L'URL de votre backend FastAPI
          accessKey: "VOTRE_CLE_D_ACCES", // Votre clé pour accéder à /api/chat pour éviter les bots
          openByDefault: "true", // "true" pour ouvrir le chat par défaut
          maxConversationLength: 50, // Nombre max de messages à envoyer au backend
          welcomeMessage: "Bonjour ! Comment puis-je vous aider ?", // Message de bienvenue
        });
      });
    </script>
    ```

    *Note :* La classe `IaatChatbot` est rendue disponible globalement via `window.IaatChatbot` après l'inclusion du script. L'utilisation de `DOMContentLoaded` assure que le DOM est entièrement chargé avant d'essayer d'instancier le chatbot.

### Administration de la configuration

Les deux routes nécessitent `Authorization: Bearer <ADMIN_API_TOKEN>` :

| Méthode | Route | Réponse (200) |
|---|---|---|
| GET | `/api/admin/config` | Les quatre valeurs enregistrées dans SQLite |
| GET | `/api/admin/config/models` | Noms de modèles du Gateway, sans clé ni métadonnées internes |
| PATCH | `/api/admin/config` | La configuration complète après modification atomique |

Le PATCH accepte un objet JSON partiel non vide, par exemple :

```json
{"MODEL": "qwen3", "MODEL_2": "", "RAG_SYSTEM_PROMPT_2": "Réponds à partir des documents."}
```

Seules les clés `MODEL`, `MODEL_2`, `RAG_SYSTEM_PROMPT` et `RAG_SYSTEM_PROMPT_2` sont autorisées, avec des valeurs strictement textuelles. `MODEL` ne peut pas être vide ou composé uniquement d'espaces. `MODEL_2` accepte `""` pour utiliser `MODEL`, mais pas les espaces seuls. Les prompts peuvent être vides et sont conservés à l'identique. Les clés absentes restent inchangées ; toute erreur annule la mise à jour entière.

Les changements persistent dans SQLite et s'appliquent aux nouvelles requêtes de chat sans redémarrage ni réindexation. Les requêtes déjà engagées conservent leur configuration. Aucun secret n'est exposé ou modifiable par ces routes. Réponses d'erreur : `401` (authentification), `422` (requête invalide), `503` (SQLite temporairement verrouillé), `500` (défaillance interne).

Les profils dynamiques sont administrés avec le même token via `GET/POST /api/admin/profiles`, `PATCH /api/admin/profiles/{id}` et `PUT /api/admin/profiles/active` (`{"profile_ids": [...]}`). La création accepte `label` et, pour une copie inactive, `source_profile_id`. Seul `MAX_PROFILES` règle la capacité (défaut : `2`) : avec `1`, seul le profil 1 est actif ; à partir de `2`, les profils historiques 1 et 2 sont actifs et protégés contre le remplacement. Au-delà, les places supplémentaires restent libres jusqu’à leur affectation explicite, sans création automatique de profils. Le champ API `required_profile_ids` est conservé pour compatibilité et calculé depuis cette capacité.

`GET /api/admin/profiles/slots` fournit les profils et les emplacements dans un instantané cohérent. `PUT /api/admin/profiles/slots/{position}` accepte `expected_profile_id` (l'occupant affiché, ou `null`), puis soit `profile_id` pour activer un profil enregistré (`null` libère la place), soit `create: {"label": "Campus", "source_profile_id": 2}` pour créer et affecter un profil. Les champs initiaux facultatifs passent dans `changes` ; `own_rag_context: true` associe un corpus propre au nouvel ID. Création, paramètres, activation et remplacement sont atomiques : aucune création ne subsiste en cas d'échec. Un occupant modifié entre-temps ou un profil obligatoire provoque un refus `409`. Les routes précédentes restent compatibles.

Les migrations SQLite passent par la version 2 (`profile_slots`), puis la version 3 (`rag_corpora` : propriétaire permanent, chemin documentaire stable et nom modifiable). Elles conservent les profils, les emplacements, les valeurs enregistrées et l’archive historique. Au démarrage, une réduction de `MAX_PROFILES` désactive les profils excédentaires sans supprimer leurs paramètres, associations ou corpus. Les profils historiques ont priorité, puis les profils supplémentaires sont conservés dans l’ordre des emplacements occupés. Le profil 2 reste enregistré lorsqu’une capacité de `1` le rend inactif ; il est réactivé si la capacité revient à au moins `2`. Une hausse laisse les places supplémentaires disponibles pour réactiver les autres profils enregistrés ou en créer de nouveaux. Sauvegardez SQLite avant mise à jour ; les anciennes versions de l'application ne prennent pas en charge ce schéma.

Les numéros d'emplacement ne remplacent jamais les IDs transmis dans `/api/chat?type=<ID>`. Les templates historiques restent inchangés : Moodle nécessite les profils 1 et 2 actifs pour ses deux choix. Le template optionnel `profiles_demo.j2` permet de tester d'autres IDs actifs via `INDEX_TEMPLATE_FILE`.

Pour tous les profils, y compris 1 et 2, le PATCH accepte `rag_context_profile_id` : il désigne directement le propriétaire permanent du corpus utilisé, indépendamment de son propre choix de corpus. `null` retire l'association. Un nouveau choix de corpus partagé doit désigner un autre profil actif ; l’API refuse un propriétaire inactif avec `409`. Les corpus des profils inactifs et les associations déjà enregistrées restent conservés. La liste « Corpus partagé » ne propose que les autres profils actifs et se met à jour après désactivation ou réactivation. L’inventaire administratif des corpus reste complet, notamment pour les copies documentaires. Un changement de sélection ne copie ni documents ni paramètres et ne déclenche ni réindexation ni suppression. Aucun chemin documentaire n'est accepté par l'API.

À première installation, les paramètres des profils 1 et 2 sont enregistrés depuis l'environnement. Si `RAG_SYSTEM_PROMPT_2` est absent ou vide, le prompt de Profil 1 est copié une seule fois dans Profil 2 et apparaît immédiatement dans Configuration. Le modèle de Profil 2 reste indépendant, avec son repli historique vers le modèle principal lorsqu'il est vide. Sans `RAG_DOCS_DIR_2`, Profil 2 utilise initialement le corpus de Profil 1 ; sinon il utilise le sien. SQLite fait ensuite autorité, y compris pour un prompt volontairement vidé. Un profil créé vide ne reçoit automatiquement ni modèle ni prompt ; une copie de profil reprend ces valeurs et l'association documentaire sans copier les documents.

Le reranking par profil est configuré via `GET/PUT/PATCH /api/admin/profiles/{id}/reranker` (même token `ADMIN_API_TOKEN`). Le `PUT` reçoit `enabled`, `model` et `top_n`. Le `PATCH` modifie uniquement les champs transmis. Le champ `retrieval_k` est modifiable dans la configuration du profil via `PATCH /api/admin/profiles/{id}` et reste accepté en option dans le `PUT` du reranking. `retrieval_k` fixe la limite de recherche dans les deux modes ; `top_n` contrôle le nombre de résultats après reranking. Le reranking est désactivé par défaut pour les nouvelles configurations. Le CSV enrichi indique la limite configurée dans `retrieval_k` et le nombre de passages récupérés avant reranking dans `retrieved_count`. Pour les anciens CSV enrichis, seule la seconde mesure est disponible. La construction et la validation de l'index (`build_index`, `validate_new_table`) désactivent explicitement le reranker : elles n'appellent jamais le service externe. Le `PUT` et le `PATCH` refusent `top_n > retrieval_k` quand `enabled=true` (422) ; le `GET` retourne les valeurs enregistrées sans validation, ce qui permet à l'interface de charger et corriger une configuration initiale incohérente. Sur une base neuve, `RAG_RETRIEVAL_K` (défaut `10`) fixe la valeur initiale ; sur une base existante, la migration remplit `retrieval_k = max(10, top_n)` par profil.

Les chemins historiques sont conservés. Les autres corpus, dont le corpus propre de Profil 2 sans `RAG_DOCS_DIR_2`, résident dans `LANCEDB_PATH/documents/<ID du propriétaire>`. SQLite, le volume LanceDB entier et les répertoires historiques doivent persister ensemble et conserver leurs points de montage. Les chemins qui se chevauchent sont refusés sans déplacement implicite. Utilisez un seul processus backend par répertoire LanceDB : les verrous documentaires et réservations des lecteurs sont locaux au processus.

Les endpoints documentaires et de réindexation existants acceptent `scope=used` (défaut) ou `scope=own`. Un emprunteur peut lire le corpus utilisé, mais seul le profil propriétaire peut le modifier et le réindexer. `scope=own` permet d'administrer le corpus permanent du profil même lorsque son chat en utilise un autre.

| Méthode | Route | Action |
|---|---|---|
| GET | `/api/admin/rag/corpora` | Corpus et propriétaires, actifs ou inactifs, sans chemins de déploiement |
| GET | `/api/admin/rag/{profil}/corpus?scope=own` | État du corpus propre et de son index |
| PATCH | `/api/admin/rag/{profil}/corpus` | Renommer le corpus propre avec `{"display_name": "Mon corpus"}` |
| POST | `/api/admin/rag/{profil}/corpus` | Initialiser son répertoire sans écraser les données existantes ni indexer |
| POST | `/api/admin/rag/{profil}/corpus/copy` | Copier un corpus avec `{"source_owner_id": 1, "display_name": "Copie indépendante"}` ; réponse `202` |

La copie exige une destination vide sans index existant. Son nom proposé est `Copie de <nom source>`. Les documents originaux et dossiers vides sont copiés ; les index LanceDB restent indépendants. Les mutations de la source renvoient `409` pendant la copie des fichiers, tandis que les recherches continuent sur l'index publié. La source est libérée avant l'indexation de la destination. La sélection du chat reste inchangée. Le suivi utilise `/reindex/status?scope=own`. Si seule l'indexation échoue, les documents complets sont conservés et `/reindex?scope=own` permet de la relancer. Les copies interrompues sont récupérées au démarrage ; une collision avec des fichiers étrangers à l'opération est signalée sans écrasement.

Dans **Documents → Réindexation**, choisissez le modèle d’embedding. Au démarrage de la réindexation, le backend demande un vecteur d’essai à la gateway et en mesure la longueur. L’index enregistre le modèle et cette dimension, qui est affichée dans les détails de l’index actif. Si la détection échoue, la réindexation signale l’erreur et l’index actif reste disponible.

Après une mise à jour, tout ancien index dont les métadonnées d’embedding sont absentes ou invalides doit être reconstruit manuellement dans **Documents → Réindexation**, depuis le profil propriétaire du corpus. Les requêtes RAG qui utilisent cet index renvoient une erreur `503` jusqu’à ce que la réindexation réussisse.

Après ajout ou modification de documents, déclenchez une réindexation manuelle. Le démarrage ne construit pas d'index pour un corpus vide. En mode RAG, un contexte absent ou un index indisponible renvoie `503`, sans repli vers un autre corpus ou le proxy. Avec `RAG_MODE=false`, le chat reste en mode proxy et les routes RAG ne sont pas enregistrées. Les pages Streamlit utilisent le mode RAG retourné par le backend.

### 5. Exécution des tests

Pour exécuter les tests unitaires du backend et de l'interface Streamlit, exécutez la commande suivante à la racine du projet :
```bash
uv run pytest
```

Un smoke test RAG hors-ligne (stubs locaux, sans réseau) est également disponible :
```bash
uv run python tests/smoke_rag.py
```

### 6. Linting et Formatage

Ce projet utilise Ruff pour le code Python afin de maintenir la qualité et la cohérence du code.

-   **Python (Ruff) :**
    ```bash
    uv run ruff check .
    uv run ruff format .
    ```
-   **Type checking (ty) :**
    ```bash
    uv run ty check main.py rag.py rag_index.py rag_admin.py
    ```

## Licence

Le code de ce projet est distribué sous licence [MIT](LICENSE).

## Ressources non redistribuables

Certaines ressources graphiques incluses dans ce dépôt appartiennent à des tiers et **ne sont pas couvertes par la licence MIT** :

- **Polices UnistraA** (`static/fonts/UnistraA-*.ttf`) — polices institutionnelles de l'Université de Strasbourg.
- **Logos institutionnels** (`static/images/`) — logos de l'Université de Strasbourg, UMPV, INP Toulouse, label Campus France, etc.

Ces ressources sont fournies pour le développement de l'application et doivent être retirées avant toute redistribution. Les autres polices (Lato, Luciole) sont distribuées sous licence [SIL Open Font License](static/fonts/LICENSE.txt).
