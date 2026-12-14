# Inscripote

[![CI](https://github.com/unistra/inscripote/actions/workflows/ci.yml/badge.svg)](https://github.com/unistra/inscripote/actions/workflows/ci.yml)
[![coverage](https://unistra.github.io/inscripote/coverage-badge.svg)](https://github.com/unistra/inscripote/actions/workflows/ci.yml)

![Capture d'écran du Chatbot](screenshot.png)

Backend FastAPI (Python) pour le chatbot Inscripote. Sert de proxy sécurisé pour protéger la clé API LLM, sert les pages HTML qui intègrent le chatbot, et fournit une interface d'administration Streamlit pour la gestion RAG et les logs.

Le frontend (composant popup) est dans un [projet séparé](https://github.com/unistra/iaat-chatbot/) distribué via NPM.

## Fonctionnalités

- **Proxy LLM sécurisé** : protège la clé API, proxy vers un endpoint OpenAI-compatible (streaming et non-streaming)
- **Mode RAG** : injection de contexte depuis un index LanceDB (embeddings hybrides + reranking optionnel)
- **Multi-profils** : plusieurs profils de chat avec modèles, prompts et corpus indépendants
- **Interface admin (Streamlit)** : gestion des documents RAG, réindexation, configuration des profils, test du chatbot, téléchargement des logs
- **Logs de conversation** : un fichier CSV par jour, avec format enrichi optionnel (passages RAG, timings, codes d'erreur)

## Démarrage rapide

### Avec Docker Compose (recommandé)

```bash
cp .env.example .env
# Éditer .env avec vos valeurs (API_KEY, API_URL, MODEL, etc.)
docker compose up -d
```

| Service | Port | Rôle |
|---|---|---|
| `chatbot` | 8000 | Backend FastAPI |
| `streamlit` | 8501 | Interface d'administration |

- Chatbot : `http://localhost:8000`
- Admin : `http://localhost:8501` (connexion : `ADMIN_API_TOKEN`)

Les données persistent dans des volumes Docker (`chatbot_documents`, `chatbot_documents2`, `chatbot_lancedb`, `chatbot_logs`, `chatbot_config`).

### En développement

```bash
uv sync              # Installe les dépendances
uv run uvicorn main:app --reload   # Backend sur :8000
uv run streamlit run streamlit_asgi.py   # Admin sur :8501
```

Prérequis : Python 3.13+, [uv](https://docs.astral.sh/uv/).

## Variables d'environnement

Copier `.env.example` → `.env`. Les variables requises : `API_KEY`, `API_URL`, `MODEL`, `CHATBOT_ACCESS_KEY`, `ADMIN_API_TOKEN`. En mode RAG : `API_BASE` et `RAG_EMBEDDING_MODEL` aussi.

Toutes les variables et leurs défauts sont documentés dans [`.env.example`](.env.example).

## Interface d'administration

Accessible sur le port 8501 (connexion : `ADMIN_API_TOKEN`). Pages :

- **Logs** : liste et téléchargement des fichiers CSV de conversation
- **Documents RAG** : CRUD des documents, création de dossiers, réindexation manuelle
- **Configuration** : gestion des profils (nom, modèle, prompt), places disponibles
- **Chatbot** : test du chatbot via `/api/chat`, historique par profil

## Tests et qualité

```bash
uv run pytest                    # Tests unitaires
uv run python tests/smoke_rag.py # Smoke test RAG (hors-ligne)
uv run ruff check .             # Lint
uv run ruff format .            # Format
uv run ty check .                                       # Type check
```

Ces vérifications sont exécutées automatiquement en CI (GitHub Actions, workflow [`.github/workflows/ci.yml`](.github/workflows/ci.yml)) sur chaque pull request et chaque push vers `master` ou `develop` : un job `lint` (ruff + ty) et un job `test` (pytest avec rapport de couverture `coverage.xml` en artifact).

## Clé d'accès du chat : publique par design

Le chatbot est **public par design** : `CHATBOT_ACCESS_KEY`, embarquée dans le HTML des pages, n'est **pas un secret** — c'est un bloqueur basique qui écarte les scripts aveugles, pas un attaquant déterminé. La clé LLM (`API_KEY`), elle, reste côté serveur.

Le contrôle du trafic abusif (coût, quota LLM) se fait **en amont** : proxy inverse ou gateway LLM. L'application borne les payloads (nombre de messages, longueur du contenu) et rejette les messages `system` clients.

## Protection anti-framing (clickjacking)

Toutes les réponses HTTP de l'application portent `Content-Security-Policy: frame-ancestors 'none'` et `X-Frame-Options: DENY` (middleware `api/security_headers.py`) : aucune page ne peut être intégrée dans une iframe tierce. Le backend FastAPI l'applique via son middleware ; l'interface d'administration Streamlit est servie par le wrapper ASGI `streamlit_asgi.py` (`st.App` + le même middleware), le serveur Streamlit n'émettant aucun en-tête de ce type par défaut. Si un encadrement légitime devient nécessaire, remplacer `'none'` par une liste d'origines explicites — `'self'` ne couvre pas les sous-domaines.

## API admin

Les routes `/api/admin/*` sont protégées par `Authorization: Bearer <ADMIN_API_TOKEN>`. Voir [AGENTS.md](AGENTS.md) pour la documentation détaillée des endpoints (configuration, profils, corpus, réindexation).

## Licence

Le code de ce projet est distribué sous licence [MIT](LICENSE).

## Ressources non redistribuables

Certaines ressources graphiques incluses dans ce dépôt appartiennent à des tiers et **ne sont pas couvertes par la licence MIT** :

- **Polices UnistraA** (`static/fonts/UnistraA-*.ttf`) — polices institutionnelles de l'Université de Strasbourg.
- **Logos institutionnels** (`static/images/`) — logos de l'Université de Strasbourg, UMPV, INP Toulouse, label Campus France, etc.

Ces ressources sont fournies pour le développement de l'application et doivent être retirées avant toute redistribution. Les autres polices (Lato, Luciole) sont distribuées sous licence [SIL Open Font License](static/fonts/LICENSE.txt).
