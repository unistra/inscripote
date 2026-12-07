"""
Test de non-régression pour la correction C1 : chargement de .env avant les imports.

Vérifie que dans main.py, load_dotenv() est appelé avant l'import des modules
qui lisent les variables d'environnement à l'import (core.rag.*).
"""

from pathlib import Path


def test_main_loads_dotenv_before_routers_import():
    """
    Vérifie que dans main.py, load_dotenv() est appelé avant l'import des routeurs.

    Ce test analyse le code source de main.py pour vérifier l'ordre des imports.
    C'est le test le plus fiable car il ne dépend pas de l'état du module
    (core.rag peut déjà être importé par d'autres tests).
    """
    main_path = Path(__file__).parent.parent / "main.py"
    with open(main_path, "r", encoding="utf-8") as f:
        content = f.read()

    # Trouver la position de load_dotenv()
    load_dotenv_pos = content.find("load_dotenv()")
    assert load_dotenv_pos != -1, "load_dotenv() not found in main.py"

    # Trouver la position des imports de routers
    rag_admin_import_pos = content.find("from api.routes.rag_admin import")
    logs_admin_import_pos = content.find("from api.routes.logs_admin import")

    assert rag_admin_import_pos != -1, (
        "from api.routes.rag_admin import not found in main.py"
    )
    assert logs_admin_import_pos != -1, (
        "from api.routes.logs_admin import not found in main.py"
    )

    # load_dotenv() doit être AVANT les imports de routers
    assert load_dotenv_pos < rag_admin_import_pos, (
        f"load_dotenv() (pos {load_dotenv_pos}) must be before api.routes.rag_admin import (pos {rag_admin_import_pos})"
    )
    assert load_dotenv_pos < logs_admin_import_pos, (
        f"load_dotenv() (pos {load_dotenv_pos}) must be before api.routes.logs_admin import (pos {logs_admin_import_pos})"
    )
