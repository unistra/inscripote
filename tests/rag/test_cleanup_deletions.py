import asyncio
import json
import os
import threading
import time
from unittest.mock import AsyncMock, MagicMock
import lancedb
import pytest
from core.rag import admin as rag_admin
from core.rag import index as rag_index

from harness import _setup


# --- Cleanup old tables ---


def test_cleanup_old_tables_keeps_active_and_previous(tmp_path, monkeypatch):
    """Garde la table active et la plus récente, programme la suppression des autres."""
    lancedb_dir = tmp_path / "lancedb"
    lancedb_dir.mkdir()
    monkeypatch.setattr(rag_index, "LANCEDB_PATH", str(lancedb_dir))

    conn = lancedb.connect(str(lancedb_dir))
    for name in (
        "rag_profile_1",
        "rag_profile_1_reindex_old1",
        "rag_profile_1_reindex_old2",
        "rag_profile_1_reindex_prev",
    ):
        conn.create_table(name, data=[{"vector": [0.0], "id": "1"}])

    # Simuler des mtimes différents : prev est la plus récente
    import os
    import time as time_mod

    base = time_mod.time()
    os.utime(lancedb_dir / "rag_profile_1.lance", (base - 300, base - 300))
    os.utime(lancedb_dir / "rag_profile_1_reindex_old1.lance", (base - 200, base - 200))
    os.utime(lancedb_dir / "rag_profile_1_reindex_old2.lance", (base - 100, base - 100))
    os.utime(lancedb_dir / "rag_profile_1_reindex_prev.lance", (base, base))

    rag_index._write_pointer_atomic({"1": {"table": "rag_profile_1"}})

    rag_index.cleanup_old_tables("1")

    # Les tables ne sont pas supprimées immédiatement
    remaining = set(conn.list_tables().tables)
    assert remaining == {
        "rag_profile_1",
        "rag_profile_1_reindex_old1",
        "rag_profile_1_reindex_old2",
        "rag_profile_1_reindex_prev",
    }

    # Les tables à supprimer sont dans pending_deletes.json
    pending = rag_index._load_pending_deletes()
    assert "rag_profile_1_reindex_old1" in pending
    assert "rag_profile_1_reindex_old2" in pending
    assert "rag_profile_1_reindex_prev" not in pending


def test_cleanup_old_tables_single_table(tmp_path, monkeypatch):
    """Une seule table (active) : rien n'est supprimé."""
    lancedb_dir = tmp_path / "lancedb"
    lancedb_dir.mkdir()
    monkeypatch.setattr(rag_index, "LANCEDB_PATH", str(lancedb_dir))

    conn = lancedb.connect(str(lancedb_dir))
    conn.create_table("rag_profile_1", data=[{"vector": [0.0], "id": "1"}])
    rag_index._write_pointer_atomic({"1": {"table": "rag_profile_1"}})

    rag_index.cleanup_old_tables("1")

    remaining = set(conn.list_tables().tables)
    assert remaining == {"rag_profile_1"}


def test_cleanup_old_tables_no_pointer(tmp_path, monkeypatch):
    """Pas de pointeur : pas d'exception, rien n'est supprimé."""
    lancedb_dir = tmp_path / "lancedb"
    lancedb_dir.mkdir()
    monkeypatch.setattr(rag_index, "LANCEDB_PATH", str(lancedb_dir))

    conn = lancedb.connect(str(lancedb_dir))
    conn.create_table("rag_profile_1", data=[{"vector": [0.0], "id": "1"}])

    # Pas de pointeur écrit
    rag_index.cleanup_old_tables("1")

    remaining = set(conn.list_tables().tables)
    assert remaining == {"rag_profile_1"}


def test_cleanup_old_tables_schedules_deletion(tmp_path, monkeypatch):
    """cleanup_old_tables programme la suppression au lieu de supprimer immédiatement."""
    lancedb_dir = tmp_path / "lancedb"
    lancedb_dir.mkdir()
    monkeypatch.setattr(rag_index, "LANCEDB_PATH", str(lancedb_dir))

    conn = lancedb.connect(str(lancedb_dir))
    for name in (
        "rag_profile_1",
        "rag_profile_1_reindex_old1",
        "rag_profile_1_reindex_old2",
        "rag_profile_1_reindex_prev",
    ):
        conn.create_table(name, data=[{"vector": [0.0], "id": "1"}])

    import os
    import time as time_mod

    base = time_mod.time()
    os.utime(lancedb_dir / "rag_profile_1.lance", (base - 300, base - 300))
    os.utime(lancedb_dir / "rag_profile_1_reindex_old1.lance", (base - 200, base - 200))
    os.utime(lancedb_dir / "rag_profile_1_reindex_old2.lance", (base - 100, base - 100))
    os.utime(lancedb_dir / "rag_profile_1_reindex_prev.lance", (base, base))

    rag_index._write_pointer_atomic({"1": {"table": "rag_profile_1"}})

    rag_index.cleanup_old_tables("1")

    # Les tables ne sont pas supprimées immédiatement
    remaining = set(conn.list_tables().tables)
    assert remaining == {
        "rag_profile_1",
        "rag_profile_1_reindex_old1",
        "rag_profile_1_reindex_old2",
        "rag_profile_1_reindex_prev",
    }

    # Les tables à supprimer sont dans pending_deletes.json
    pending = rag_index._load_pending_deletes()
    assert "rag_profile_1_reindex_old1" in pending
    assert "rag_profile_1_reindex_old2" in pending
    assert "rag_profile_1_reindex_prev" not in pending


def test_process_pending_deletions_after_delay(tmp_path, monkeypatch):
    """process_pending_deletions supprime les tables après le délai."""
    lancedb_dir = tmp_path / "lancedb"
    lancedb_dir.mkdir()
    monkeypatch.setattr(rag_index, "LANCEDB_PATH", str(lancedb_dir))

    conn = lancedb.connect(str(lancedb_dir))
    conn.create_table("rag_profile_1", data=[{"vector": [0.0], "id": "1"}])
    conn.create_table("rag_profile_1_reindex_old", data=[{"vector": [0.0], "id": "1"}])

    # Simuler une suppression programmée il y a 61 secondes
    import time as time_mod

    rag_index._write_pending_deletes_atomic(
        {"rag_profile_1_reindex_old": time_mod.time() - 61}
    )

    rag_index.process_pending_deletions()

    remaining = set(conn.list_tables().tables)
    assert remaining == {"rag_profile_1"}

    # Le fichier pending_deletes.json est vide
    pending = rag_index._load_pending_deletes()
    assert pending == {}


def test_process_pending_deletions_before_delay(tmp_path, monkeypatch):
    """process_pending_deletions ne supprime pas avant le délai."""
    lancedb_dir = tmp_path / "lancedb"
    lancedb_dir.mkdir()
    monkeypatch.setattr(rag_index, "LANCEDB_PATH", str(lancedb_dir))

    conn = lancedb.connect(str(lancedb_dir))
    conn.create_table("rag_profile_1", data=[{"vector": [0.0], "id": "1"}])
    conn.create_table("rag_profile_1_reindex_old", data=[{"vector": [0.0], "id": "1"}])

    # Simuler une suppression programmée il y a 30 secondes (délai = 60s)
    import time as time_mod

    rag_index._write_pending_deletes_atomic(
        {"rag_profile_1_reindex_old": time_mod.time() - 30}
    )

    rag_index.process_pending_deletions()

    # La table est toujours là
    remaining = set(conn.list_tables().tables)
    assert remaining == {"rag_profile_1", "rag_profile_1_reindex_old"}

    # Le fichier pending_deletes.json contient toujours la table
    pending = rag_index._load_pending_deletes()
    assert "rag_profile_1_reindex_old" in pending


def test_process_pending_deletions_missing_table(tmp_path, monkeypatch):
    """process_pending_deletions gère une table déjà supprimée."""
    lancedb_dir = tmp_path / "lancedb"
    lancedb_dir.mkdir()
    monkeypatch.setattr(rag_index, "LANCEDB_PATH", str(lancedb_dir))

    conn = lancedb.connect(str(lancedb_dir))
    conn.create_table("rag_profile_1", data=[{"vector": [0.0], "id": "1"}])

    # Simuler une suppression programmée pour une table qui n'existe plus
    import time as time_mod

    rag_index._write_pending_deletes_atomic(
        {"rag_profile_1_reindex_gone": time_mod.time() - 61}
    )

    rag_index.process_pending_deletions()

    # Pas d'exception, le fichier est vide
    pending = rag_index._load_pending_deletes()
    assert pending == {}


def test_process_pending_deletions_skips_active_table(tmp_path, monkeypatch):
    """process_pending_deletions ne supprime pas une table qui est devenue active.

    La table active est retirée des suppressions programmées (elle ne doit
    plus y figurer) et reste présente dans LanceDB.
    """
    lancedb_dir = tmp_path / "lancedb"
    lancedb_dir.mkdir()
    monkeypatch.setattr(rag_index, "LANCEDB_PATH", str(lancedb_dir))

    conn = lancedb.connect(str(lancedb_dir))
    conn.create_table("rag_profile_1", data=[{"vector": [0.0], "id": "1"}])
    conn.create_table("rag_profile_1_reindex_old", data=[{"vector": [0.0], "id": "1"}])

    # Le pointeur référence la table "old" (elle est devenue active)
    rag_index._write_pointer_atomic({"1": {"table": "rag_profile_1_reindex_old"}})

    # Simuler une suppression programmée il y a 61 secondes
    import time as time_mod

    rag_index._write_pending_deletes_atomic(
        {"rag_profile_1_reindex_old": time_mod.time() - 61}
    )

    rag_index.process_pending_deletions()

    # La table active n'est pas supprimée
    remaining = set(conn.list_tables().tables)
    assert "rag_profile_1_reindex_old" in remaining

    # La table active est retirée des suppressions programmées
    pending = rag_index._load_pending_deletes()
    assert "rag_profile_1_reindex_old" not in pending


def test_cleanup_old_tables_excludes_reindexing_table(tmp_path, monkeypatch):
    """cleanup_old_tables n'exclut pas la table en cours de reindexation."""
    lancedb_dir = tmp_path / "lancedb"
    lancedb_dir.mkdir()
    monkeypatch.setattr(rag_index, "LANCEDB_PATH", str(lancedb_dir))

    conn = lancedb.connect(str(lancedb_dir))
    for name in (
        "rag_profile_1",
        "rag_profile_1_reindex_old1",
        "rag_profile_1_reindex_old2",
        "rag_profile_1_reindex_reindexing",
    ):
        conn.create_table(name, data=[{"vector": [0.0], "id": "1"}])

    # Simuler une reindexation en cours
    import json

    status_file = lancedb_dir / "reindex_status_1.json"
    status_file.write_text(
        json.dumps(
            {
                "status": "RUNNING",
                "new_table": "rag_profile_1_reindex_reindexing",
            }
        )
    )

    rag_index._write_pointer_atomic({"1": {"table": "rag_profile_1"}})

    rag_index.cleanup_old_tables("1")

    # La table en reindexation n'est pas programmée pour suppression
    pending = rag_index._load_pending_deletes()
    assert "rag_profile_1_reindex_reindexing" not in pending
    # La table active n'est pas programmée pour suppression
    assert "rag_profile_1" not in pending
    # Une des anciennes tables est programmée pour suppression (l'autre est conservée)
    assert (
        "rag_profile_1_reindex_old1" in pending
        or "rag_profile_1_reindex_old2" in pending
    )


def test_schedule_table_deletion_concurrent(tmp_path, monkeypatch):
    """_schedule_table_deletion est thread-safe : deux threads en parallèle."""
    lancedb_dir = tmp_path / "lancedb"
    lancedb_dir.mkdir()
    monkeypatch.setattr(rag_index, "LANCEDB_PATH", str(lancedb_dir))

    import threading

    barrier = threading.Barrier(2)

    def schedule(table_name):
        barrier.wait()
        rag_index._schedule_table_deletion(table_name)

    t1 = threading.Thread(target=schedule, args=("table_a",))
    t2 = threading.Thread(target=schedule, args=("table_b",))
    t1.start()
    t2.start()
    t1.join()
    t2.join()

    # Les deux tables sont dans pending_deletes.json
    pending = rag_index._load_pending_deletes()
    assert "table_a" in pending
    assert "table_b" in pending


# --- Registre des tables en cours d'utilisation (point 1) ---


def test_table_in_use_context_manager_success(tmp_path, monkeypatch):
    """Le compteur d'utilisation est libéré après un succès."""
    lancedb_dir = tmp_path / "lancedb"
    lancedb_dir.mkdir()
    monkeypatch.setattr(rag_index, "LANCEDB_PATH", str(lancedb_dir))

    assert not rag_index.is_table_in_use("t1")
    with rag_index.table_in_use("t1"):
        assert rag_index.is_table_in_use("t1")
        assert rag_index.in_use_tables() == {"t1"}
    assert not rag_index.is_table_in_use("t1")
    assert rag_index.in_use_tables() == set()


def test_table_in_use_context_manager_exception(tmp_path, monkeypatch):
    """Le compteur d'utilisation est libéré après une exception."""
    lancedb_dir = tmp_path / "lancedb"
    lancedb_dir.mkdir()
    monkeypatch.setattr(rag_index, "LANCEDB_PATH", str(lancedb_dir))

    with pytest.raises(RuntimeError, match="boom"):
        with rag_index.table_in_use("t1"):
            assert rag_index.is_table_in_use("t1")
            raise RuntimeError("boom")
    assert not rag_index.is_table_in_use("t1")


def test_table_in_use_context_manager_nested(tmp_path, monkeypatch):
    """Le compteur est incrémenté/décrémenté de façon équilibrée (imbriquement)."""
    lancedb_dir = tmp_path / "lancedb"
    lancedb_dir.mkdir()
    monkeypatch.setattr(rag_index, "LANCEDB_PATH", str(lancedb_dir))

    with rag_index.table_in_use("t1"):
        assert rag_index.is_table_in_use("t1")
        with rag_index.table_in_use("t1"):
            assert rag_index.is_table_in_use("t1")
        # Le premier niveau est toujours actif
        assert rag_index.is_table_in_use("t1")
    assert not rag_index.is_table_in_use("t1")


def test_blocked_search_protects_table_from_reindex_and_cleanup(tmp_path, monkeypatch):
    """Une recherche RAG bloquée conserve une table comme "utilisée" : deux
    réindexations/nettoyages ne peuvent pas la supprimer. Elle devient
    supprimable après la fin de la recherche."""
    lancedb_dir = tmp_path / "lancedb"
    lancedb_dir.mkdir()
    monkeypatch.setattr(rag_index, "LANCEDB_PATH", str(lancedb_dir))

    conn = lancedb.connect(str(lancedb_dir))
    conn.create_table("rag_profile_1", data=[{"vector": [0.0], "id": "1"}])
    conn.create_table("rag_profile_1_reindex_old", data=[{"vector": [0.0], "id": "1"}])
    rag_index._write_pointer_atomic({"1": {"table": "rag_profile_1"}})

    import time as time_mod

    # La table "old" est programmée pour suppression depuis 61 s.
    rag_index._write_pending_deletes_atomic(
        {"rag_profile_1_reindex_old": time_mod.time() - 61}
    )

    # Simuler une recherche bloquée qui utilise la table "old".
    with rag_index.table_in_use("rag_profile_1_reindex_old"):
        # Un nettoyage ne programme pas la table en cours d'utilisation.
        rag_index.cleanup_old_tables("1")
        pending = rag_index._load_pending_deletes()
        assert "rag_profile_1_reindex_old" not in pending

        # Le traitement des suppressions différées ne la supprime pas.
        rag_index.process_pending_deletions()
        remaining = set(conn.list_tables().tables)
        assert "rag_profile_1_reindex_old" in remaining
        # Elle est retirée des suppressions programmées (comportement sûr).
        pending = rag_index._load_pending_deletes()
        assert "rag_profile_1_reindex_old" not in pending

    # Après la fin de la recherche, la table n'est plus protégée.
    assert not rag_index.is_table_in_use("rag_profile_1_reindex_old")
    rag_index._write_pending_deletes_atomic(
        {"rag_profile_1_reindex_old": time_mod.time() - 61}
    )
    rag_index.process_pending_deletions()
    remaining = set(conn.list_tables().tables)
    assert "rag_profile_1_reindex_old" not in remaining


def test_process_pending_deletions_invalid_pointer_deletes_nothing(
    tmp_path, monkeypatch
):
    """Si le pointeur est invalide, aucune table n'est supprimée."""
    lancedb_dir = tmp_path / "lancedb"
    lancedb_dir.mkdir()
    monkeypatch.setattr(rag_index, "LANCEDB_PATH", str(lancedb_dir))

    conn = lancedb.connect(str(lancedb_dir))
    conn.create_table("rag_profile_1", data=[{"vector": [0.0], "id": "1"}])
    conn.create_table("rag_profile_1_reindex_old", data=[{"vector": [0.0], "id": "1"}])

    # Pointeur corrompu.
    pointer_file = lancedb_dir / "active_index.json"
    pointer_file.write_text("{invalid json")

    import time as time_mod

    rag_index._write_pending_deletes_atomic(
        {"rag_profile_1_reindex_old": time_mod.time() - 61}
    )

    rag_index.process_pending_deletions()

    # Aucune table n'est supprimée.
    remaining = set(conn.list_tables().tables)
    assert "rag_profile_1_reindex_old" in remaining
    # La table reste programmée (elle sera réévaluée au prochain passage).
    pending = rag_index._load_pending_deletes()
    assert "rag_profile_1_reindex_old" in pending


def test_process_pending_deletions_skips_reindexing_table(tmp_path, monkeypatch):
    """process_pending_deletions ne supprime pas une table en réindexation."""
    lancedb_dir = tmp_path / "lancedb"
    lancedb_dir.mkdir()
    monkeypatch.setattr(rag_index, "LANCEDB_PATH", str(lancedb_dir))

    conn = lancedb.connect(str(lancedb_dir))
    conn.create_table("rag_profile_1", data=[{"vector": [0.0], "id": "1"}])
    conn.create_table(
        "rag_profile_1_reindex_running", data=[{"vector": [0.0], "id": "1"}]
    )
    rag_index._write_pointer_atomic({"1": {"table": "rag_profile_1"}})

    status_file = lancedb_dir / "reindex_status_1.json"
    status_file.write_text(
        json.dumps(
            {
                "status": "RUNNING",
                "new_table": "rag_profile_1_reindex_running",
            }
        )
    )

    import time as time_mod

    rag_index._write_pending_deletes_atomic(
        {"rag_profile_1_reindex_running": time_mod.time() - 61}
    )

    rag_index.process_pending_deletions()

    remaining = set(conn.list_tables().tables)
    assert "rag_profile_1_reindex_running" in remaining
    pending = rag_index._load_pending_deletes()
    assert "rag_profile_1_reindex_running" not in pending


def test_cleanup_reconciles_pending_deletes(tmp_path, monkeypatch):
    """Une table déjà dans pending_deletes.json puis ajoutée à keep est retirée
    des suppressions programmées (opération de réconciliation)."""
    lancedb_dir = tmp_path / "lancedb"
    lancedb_dir.mkdir()
    monkeypatch.setattr(rag_index, "LANCEDB_PATH", str(lancedb_dir))

    conn = lancedb.connect(str(lancedb_dir))
    conn.create_table("rag_profile_1", data=[{"vector": [0.0], "id": "1"}])
    conn.create_table("rag_profile_1_reindex_old1", data=[{"vector": [0.0], "id": "1"}])
    conn.create_table("rag_profile_1_reindex_old2", data=[{"vector": [0.0], "id": "1"}])
    rag_index._write_pointer_atomic({"1": {"table": "rag_profile_1"}})

    import time as time_mod

    # Les deux anciennes tables sont déjà programmées pour suppression.
    rag_index._write_pending_deletes_atomic(
        {
            "rag_profile_1_reindex_old1": time_mod.time() - 61,
            "rag_profile_1_reindex_old2": time_mod.time() - 61,
        }
    )

    # Le pointeur est basculé vers old1 : elle devient active (keep).
    rag_index._write_pointer_atomic({"1": {"table": "rag_profile_1_reindex_old1"}})

    # Les créations peuvent partager le même mtime sur ce système de fichiers.
    os.utime(lancedb_dir / "rag_profile_1.lance", (100, 100))
    os.utime(lancedb_dir / "rag_profile_1_reindex_old2.lance", (200, 200))

    rag_index.cleanup_old_tables("1")

    pending = rag_index._load_pending_deletes()
    # old1 est devenue active : retirée des suppressions programmées.
    assert "rag_profile_1_reindex_old1" not in pending
    # old2 est la plus récente des autres : conservée, retirée des suppressions.
    assert "rag_profile_1_reindex_old2" not in pending
    # rag_profile_1 (l'ancienne active) n'est plus active ni la plus récente :
    # elle est programmée pour suppression.
    assert "rag_profile_1" in pending


def _multiproc_pending_deletes_worker(lancedb_path: str, table_name: str) -> None:
    """Schedule a table deletion in a fresh process using the test directory."""
    import os as _os

    _os.environ["LANCEDB_PATH"] = lancedb_path
    from core.rag import index as _rag_index

    _rag_index.LANCEDB_PATH = lancedb_path
    _rag_index._schedule_table_deletion(table_name)


def test_pending_deletes_two_processes_no_loss_no_corruption(tmp_path, monkeypatch):
    """Deux processus distincts modifient simultanément pending_deletes.json
    sans perte d'entrée ni JSON corrompu (verrou interprocessus flock)."""
    lancedb_dir = tmp_path / "lancedb"
    lancedb_dir.mkdir()
    monkeypatch.setattr(rag_index, "LANCEDB_PATH", str(lancedb_dir))

    import multiprocessing as mp

    monkeypatch.setenv("PYTHON_DOTENV_DISABLED", "1")
    ctx = mp.get_context("spawn")
    tables = [f"proc_table_{i}" for i in range(4)]
    with ctx.Pool(4) as pool:
        pool.starmap_async(
            _multiproc_pending_deletes_worker,
            [(str(lancedb_dir), t) for t in tables],
        ).get(timeout=30)

    pending = rag_index._load_pending_deletes()
    # Aucune entrée perdue, JSON valide.
    for t in tables:
        assert t in pending
    # Le fichier est un JSON valide (déjà prouvé par _load_pending_deletes).
    with open(lancedb_dir / "pending_deletes.json", "r", encoding="utf-8") as f:
        data = json.load(f)
    assert isinstance(data, dict)
    for t in tables:
        assert t in data


def test_process_pending_deletions_revalidates_before_drop(tmp_path, monkeypatch):
    """Le nettoyage revalide l'état juste avant drop_table : une table qui
    devient active (ou en cours d'utilisation) entre le calcul de to_delete et
    le drop n'est pas supprimée (limitation de la fenêtre TOCTOU)."""
    lancedb_dir = tmp_path / "lancedb"
    lancedb_dir.mkdir()
    monkeypatch.setattr(rag_index, "LANCEDB_PATH", str(lancedb_dir))

    conn = lancedb.connect(str(lancedb_dir))
    conn.create_table("rag_profile_1", data=[{"vector": [0.0], "id": "1"}])
    conn.create_table("rag_profile_1_reindex_old", data=[{"vector": [0.0], "id": "1"}])
    # Pointeur initial : rag_profile_1 est active, "old" n'est pas active.
    rag_index._write_pointer_atomic({"1": {"table": "rag_profile_1"}})

    import time as time_mod

    rag_index._write_pending_deletes_atomic(
        {"rag_profile_1_reindex_old": time_mod.time() - 61}
    )

    # Le pointeur est basculé vers "old" juste avant le drop : la revalidation
    # (qui lit le pointeur au moment du traitement) doit voir la table comme
    # active et ne pas la supprimer.
    rag_index._write_pointer_atomic({"1": {"table": "rag_profile_1_reindex_old"}})

    rag_index.process_pending_deletions()

    # La table est devenue active : elle n'est pas supprimée.
    remaining = set(conn.list_tables().tables)
    assert "rag_profile_1_reindex_old" in remaining
    pending = rag_index._load_pending_deletes()
    assert "rag_profile_1_reindex_old" not in pending


def test_process_pending_deletions_revalidates_in_use_before_drop(
    tmp_path, monkeypatch
):
    """Une table en cours d'utilisation au moment du drop n'est pas supprimée
    (revalidation immédiate)."""
    lancedb_dir = tmp_path / "lancedb"
    lancedb_dir.mkdir()
    monkeypatch.setattr(rag_index, "LANCEDB_PATH", str(lancedb_dir))

    conn = lancedb.connect(str(lancedb_dir))
    conn.create_table("rag_profile_1", data=[{"vector": [0.0], "id": "1"}])
    conn.create_table("rag_profile_1_reindex_old", data=[{"vector": [0.0], "id": "1"}])
    rag_index._write_pointer_atomic({"1": {"table": "rag_profile_1"}})

    import time as time_mod

    rag_index._write_pending_deletes_atomic(
        {"rag_profile_1_reindex_old": time_mod.time() - 61}
    )

    # La table est marquée comme utilisée (recherche en cours) au moment du
    # traitement.
    with rag_index.table_in_use("rag_profile_1_reindex_old"):
        rag_index.process_pending_deletions()

    remaining = set(conn.list_tables().tables)
    assert "rag_profile_1_reindex_old" in remaining
    pending = rag_index._load_pending_deletes()
    assert "rag_profile_1_reindex_old" in pending


def test_repeated_cleanup_cancellation_keeps_corpus_locked(tmp_path, monkeypatch):
    docs, _ = _setup(tmp_path, monkeypatch)
    started = threading.Event()
    release = threading.Event()

    def cleanup(profil):
        started.set()
        assert release.wait(5)

    monkeypatch.setattr(rag_index, "build_index", lambda *args: None)
    monkeypatch.setattr(rag_index, "validate_new_table", lambda *args: None)
    monkeypatch.setattr(rag_index, "cleanup_old_tables", cleanup)
    monkeypatch.setattr(rag_index, "update_pointer", AsyncMock())

    async def scenario():
        lock = rag_admin._corpus_lock(docs)
        lock.acquire()
        task = asyncio.create_task(rag_admin._run_reindex("1", str(docs), "new", lock))
        try:
            assert await asyncio.to_thread(started.wait, 5)
            for _ in range(5):
                task.cancel()
                await asyncio.sleep(0)
                await asyncio.sleep(0)
                assert lock.locked()
                assert not task.done()
        finally:
            release.set()
            await asyncio.wait_for(task, 5)
        assert not lock.locked()

    asyncio.run(scenario())


def test_busy_pending_table_is_deleted_after_release(tmp_path, monkeypatch):
    _, directory = _setup(tmp_path, monkeypatch)
    conn = lancedb.connect(str(directory))
    name = "rag_profile_1_reindex_old"
    conn.create_table(name, data=[{"id": "1", "vector": [0.0]}])
    rag_index._write_pending_deletes_atomic({name: time.time() - 61})
    with rag_index.table_in_use(name):
        rag_index.process_pending_deletions()
        assert name in rag_index._load_pending_deletes()
        assert name in conn.list_tables().tables
    rag_index.process_pending_deletions()
    assert name not in conn.list_tables().tables
    assert name not in rag_index._load_pending_deletes()


def test_deletion_excludes_new_reservation_until_drop_finishes(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    name = "rag_profile_1_reindex_old"
    rag_index._write_pending_deletes_atomic({name: time.time() - 61})
    attempted = threading.Event()
    reserved = threading.Event()
    threads = []

    def reserve():
        attempted.set()
        with rag_index.table_selection():
            reserved.set()

    def drop(table):
        assert table == name
        thread = threading.Thread(target=reserve)
        threads.append(thread)
        thread.start()
        assert attempted.wait(2)
        assert not reserved.wait(0.05)

    conn = MagicMock()
    conn.list_tables.return_value.tables = [name]
    conn.drop_table.side_effect = drop
    monkeypatch.setattr(rag_index.lancedb, "connect", lambda *args: conn)
    try:
        rag_index.process_pending_deletions()
    finally:
        for thread in threads:
            thread.join(timeout=2)
    assert reserved.is_set()
    conn.drop_table.assert_called_once_with(name)
