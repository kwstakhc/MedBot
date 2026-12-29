"""Transactional local SQLite persistence for the synthetic MedBot world."""
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from src.anonymize_log import redact_patient_info


class SQLiteStore:
    def __init__(self, path="data/medbot.sqlite3"):
        self.path = str(path)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS inventory (
                object_id TEXT NOT NULL, batch_id TEXT NOT NULL, zone TEXT NOT NULL,
                quantity INTEGER NOT NULL CHECK(quantity >= 0), expiry TEXT NOT NULL,
                PRIMARY KEY(object_id, batch_id))""")
            db.execute("""CREATE TABLE IF NOT EXISTS object_state (
                object_id TEXT PRIMARY KEY, is_open INTEGER NOT NULL CHECK(is_open IN (0,1)))""")
            db.execute("""CREATE TABLE IF NOT EXISTS agent_holding (
                agent_id TEXT NOT NULL, object_id TEXT NOT NULL,
                quantity INTEGER NOT NULL CHECK(quantity >= 0),
                PRIMARY KEY(agent_id, object_id))""")
            db.execute("""CREATE TABLE IF NOT EXISTS executions (
                id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL,
                tool TEXT NOT NULL, parameters TEXT NOT NULL,
                status TEXT NOT NULL, result TEXT NOT NULL)""")

    def _connect(self):
        return sqlite3.connect(self.path, timeout=10.0)

    @staticmethod
    def _safe_json(value):
        raw = json.dumps(value, ensure_ascii=False, default=str)
        return redact_patient_info(raw)

    @staticmethod
    def _write_world_snapshot(db, world):
        # Replace the complete persisted snapshot in one transaction, which
        # removes stale batches when a world is restored or its catalog changes.
        db.execute("DELETE FROM inventory")
        db.execute("DELETE FROM object_state")
        db.execute("DELETE FROM agent_holding")
        inventory = []
        for obj in world.objects.values():
            for batch in obj.batches:
                inventory.append((obj.id, batch.batch_id, batch.zone,
                                  int(batch.quantity), batch.expiry_date.isoformat()))
            db.execute("INSERT INTO object_state(object_id,is_open) VALUES(?,?)",
                       (obj.id, int(bool(obj.is_open))))
        db.executemany(
            "INSERT INTO inventory(object_id,batch_id,zone,quantity,expiry) VALUES(?,?,?,?,?)",
            inventory,
        )
        holding = []
        for agent_id, agent in world.agents.items():
            holding.extend((agent_id, object_id, int(quantity))
                           for object_id, quantity in agent.holding.items())
        db.executemany(
            "INSERT INTO agent_holding(agent_id,object_id,quantity) VALUES(?,?,?)",
            holding,
        )

    @staticmethod
    def _write_execution(db, tool, parameters, result):
        db.execute(
            "INSERT INTO executions(created_at,tool,parameters,status,result) VALUES(?,?,?,?,?)",
            (datetime.now(timezone.utc).isoformat(), tool,
             SQLiteStore._safe_json(parameters), result.get("status", "error"),
             SQLiteStore._safe_json(result)),
        )

    def save_world(self, world):
        with self._connect() as db:
            self._write_world_snapshot(db, world)

    def commit_execution(self, world, tool, parameters, result):
        """Commit a mutating tool's full state snapshot and event atomically."""
        with self._connect() as db:
            self._write_world_snapshot(db, world)
            self._write_execution(db, tool, parameters, result)

    def load_world(self, world):
        with self._connect() as db:
            counts = db.execute(
                "SELECT (SELECT COUNT(*) FROM inventory) + "
                "(SELECT COUNT(*) FROM object_state) + "
                "(SELECT COUNT(*) FROM agent_holding)"
            ).fetchone()[0]
            if not counts:
                # A new database has no snapshot; keep the deterministic seed world.
                return world

            for obj in world.objects.values():
                for batch in obj.batches:
                    batch.quantity = 0
                obj.is_open = False
            for agent in world.agents.values():
                agent.holding.clear()

            for obj_id, batch_id, quantity in db.execute(
                    "SELECT object_id,batch_id,quantity FROM inventory"):
                obj = world.objects.get(obj_id)
                if obj:
                    batch = next((item for item in obj.batches if item.batch_id == batch_id), None)
                    if batch:
                        batch.quantity = quantity
            for obj_id, is_open in db.execute("SELECT object_id,is_open FROM object_state"):
                if obj_id in world.objects:
                    world.objects[obj_id].is_open = bool(is_open)
            for agent_id, object_id, quantity in db.execute(
                    "SELECT agent_id,object_id,quantity FROM agent_holding"):
                agent = world.agents.get(agent_id)
                if agent and object_id in world.objects:
                    agent.holding[object_id] = quantity
        return world

    def record_execution(self, tool, parameters, result):
        with self._connect() as db:
            self._write_execution(db, tool, parameters, result)

    def clear_history(self):
        """Start a fresh action history while keeping the persisted world intact."""
        with self._connect() as db:
            db.execute("DELETE FROM executions")

    def history(self, limit=20):
        if type(limit) is not int or limit < 1:
            raise ValueError("limit must be a positive integer")
        with self._connect() as db:
            return db.execute(
                "SELECT created_at,tool,status,result FROM executions ORDER BY id DESC LIMIT ?",
                (min(limit, 500),),
            ).fetchall()
