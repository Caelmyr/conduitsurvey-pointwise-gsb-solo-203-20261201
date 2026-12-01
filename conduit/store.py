"""Local transactional survey library and content-addressed images."""

from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
import json
import sqlite3
from uuid import uuid4

from .imaging.values import InputError, member, now_iso, record_id, text_value
from .intake import Asset
from .survey import MAX_CAPTURES, MAX_RUNS, MAX_SURVEYS

MAX_STORAGE_BYTES = 550 * 1024 * 1024
MAX_RESULTS = 160
MAX_MARKERS = 150
MAX_RECEIPTS = 120


class Missing(LookupError):
    pass


class RevisionConflict(Exception):
    def __init__(self, current):
        self.current = current
        super().__init__("This survey changed. Reload before saving your observation.")


def identifier():
    return uuid4().hex


def json_text(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))


def json_asset(name, obj):
    return Asset(name, "application/json", (json_text(obj) + "\n").encode("utf-8"))


def read_fields(row):
    return json.loads(row["data"])


def as_record(row):
    if row is None:
        raise Missing("The requested survey item was not found.")
    item = read_fields(row)
    return {"id": row["id"], **item}


def single(connection, table, key, pipe=None):
    record_id(key)
    if pipe is None:
        row = connection.execute(f"SELECT * FROM {table} WHERE id = ?", (key,)).fetchone()
    else:
        row = connection.execute(f"SELECT * FROM {table} WHERE id = ? AND pipe_id = ?", (key, pipe)).fetchone()
    if row is None:
        raise Missing("The requested survey item was not found.")
    return row


def list_items(connection, table, pipe):
    return [
        as_record(row) for row in connection.execute(
            f"SELECT * FROM {table} WHERE pipe_id = ? ORDER BY rowid", (pipe,)
        )
    ]


def count_items(connection, table, pipe, maximum, message):
    total = connection.execute(f"SELECT COUNT(*) FROM {table} WHERE pipe_id = ?", (pipe,)).fetchone()[0]
    if total >= maximum:
        raise InputError(message)


def write_item(db, table, pipe, key, fields):
    db.execute(f"INSERT INTO {table}(id, pipe_id, data) VALUES (?, ?, ?)", (key, pipe, json_text(fields)))
    return {"id": key, **fields}


SCHEMA = """
CREATE TABLE IF NOT EXISTS assets (
    hash TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    mime TEXT NOT NULL,
    byte_count INTEGER NOT NULL CHECK (byte_count > 0),
    content BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS pipes (
    id TEXT PRIMARY KEY,
    revision INTEGER NOT NULL CHECK (revision >= 0),
    saved TEXT NOT NULL,
    data TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY,
    pipe_id TEXT NOT NULL REFERENCES pipes(id),
    data TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS captures (
    id TEXT PRIMARY KEY,
    pipe_id TEXT NOT NULL REFERENCES pipes(id),
    run_id TEXT NOT NULL REFERENCES runs(id),
    original_hash TEXT NOT NULL REFERENCES assets(hash),
    mask_hash TEXT REFERENCES assets(hash),
    working_hash TEXT NOT NULL REFERENCES assets(hash),
    data TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS markers (
    id TEXT PRIMARY KEY,
    pipe_id TEXT NOT NULL REFERENCES pipes(id),
    capture_id TEXT NOT NULL REFERENCES captures(id),
    data TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS readings (
    id TEXT PRIMARY KEY,
    pipe_id TEXT NOT NULL REFERENCES pipes(id),
    data TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS decisions (
    id TEXT PRIMARY KEY,
    pipe_id TEXT NOT NULL REFERENCES pipes(id),
    reading_id TEXT NOT NULL REFERENCES readings(id),
    ordinal INTEGER NOT NULL,
    data TEXT NOT NULL,
    UNIQUE(reading_id, ordinal)
);
CREATE TABLE IF NOT EXISTS receipts (
    id TEXT PRIMARY KEY,
    pipe_id TEXT NOT NULL REFERENCES pipes(id),
    reading_id TEXT REFERENCES readings(id),
    archive_hash TEXT NOT NULL REFERENCES assets(hash),
    data TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS demos (
    label TEXT PRIMARY KEY,
    pipe_id TEXT NOT NULL REFERENCES pipes(id)
);
CREATE INDEX IF NOT EXISTS idx_runs_pipe ON runs(pipe_id);
CREATE INDEX IF NOT EXISTS idx_captures_pipe ON captures(pipe_id);
CREATE INDEX IF NOT EXISTS idx_markers_capture ON markers(capture_id);
CREATE INDEX IF NOT EXISTS idx_readings_pipe ON readings(pipe_id);
CREATE INDEX IF NOT EXISTS idx_decisions_reading ON decisions(reading_id, ordinal);
CREATE INDEX IF NOT EXISTS idx_receipts_pipe ON receipts(pipe_id);
"""


class Library:
    def __init__(self, directory):
        self.root = Path(directory)
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / "conduit.sqlite3"
        with self.connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(SCHEMA)

    def connect(self):
        db = sqlite3.connect(self.path, timeout=12, isolation_level=None)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA busy_timeout=12000")
        return db

    @contextmanager
    def transaction(self, *, write=False):
        db = self.connect()
        try:
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    def health(self):
        with self.transaction() as db:
            return db.execute("SELECT 1 FROM pipes LIMIT 1").fetchone() is not None

    def asset(self, key, *, filename=None):
        if not isinstance(key, str) or len(key) != 64 or any(ch not in "0123456789abcdef" for ch in key):
            raise Missing("The requested evidence bytes were not found.")
        with self.transaction() as db:
            row = db.execute("SELECT * FROM assets WHERE hash = ?", (key,)).fetchone()
        if row is None:
            raise Missing("The requested evidence bytes were not found.")
        data = bytes(row["content"])
        if sha256(data).hexdigest() != key:
            raise OSError("Saved evidence did not match its checksum.")
        return Asset(filename or row["name"], row["mime"], data)

    @staticmethod
    def keep(db, assets):
        pending = {}
        for asset in assets:
            if asset is None:
                continue
            key = asset.key
            if key in pending:
                continue
            if not db.execute("SELECT 1 FROM assets WHERE hash = ?", (key,)).fetchone():
                pending[key] = asset
        if pending:
            used = db.execute("SELECT COALESCE(SUM(byte_count), 0) FROM assets").fetchone()[0]
            incoming = sum(len(asset.raw) for asset in pending.values())
            if used + incoming > MAX_STORAGE_BYTES:
                raise InputError("The local evidence library is at its 550 MiB capacity.")
            db.executemany(
                "INSERT INTO assets VALUES (?, ?, ?, ?, ?)",
                [(key, a.name, a.mime, len(a.raw), a.raw) for key, a in pending.items()],
            )

    @staticmethod
    def pipe_row(db, key, expected=None):
        row = single(db, "pipes", key)
        if expected is not None and row["revision"] != expected:
            raise RevisionConflict(row["revision"])
        return row

    @staticmethod
    def bump(db, pipe):
        revision = db.execute(
            "UPDATE pipes SET revision = revision + 1, saved = ? WHERE id = ? RETURNING revision",
            (now_iso(), pipe),
        ).fetchone()[0]
        return revision

    @staticmethod
    def new_pipe(db, pipe):
        count = db.execute("SELECT COUNT(*) FROM pipes").fetchone()[0]
        if count >= MAX_SURVEYS:
            raise InputError("This library already holds 32 surveys.")
        key = identifier()
        db.execute("INSERT INTO pipes VALUES (?, 0, ?, ?)", (key, now_iso(), json_text(pipe.as_dict())))
        return key

    def create_pipe(self, pipe):
        with self.transaction(write=True) as db:
            key = self.new_pipe(db, pipe)
        return self.get_pipe(key)

    def pipes(self):
        with self.transaction() as db:
            rows = db.execute(
                """
                SELECT pipes.*,
                    (SELECT count(*) FROM runs WHERE pipe_id=pipes.id) AS run_count,
                    (SELECT count(*) FROM captures WHERE pipe_id=pipes.id) AS capture_count
                FROM pipes ORDER BY saved DESC, rowid DESC
                """
            )
            return [
                {**as_record(row), "revision": row["revision"], "saved": row["saved"],
                 "run_count": row["run_count"], "capture_count": row["capture_count"]}
                for row in rows
            ]

    def get_pipe(self, key):
        with self.transaction() as db:
            row = self.pipe_row(db, key)
            pipe = {**as_record(row), "revision": row["revision"], "saved": row["saved"]}
            pipe["runs"] = list_items(db, "runs", key)
            pipe["captures"] = list_items(db, "captures", key)
            pipe["markers"] = list_items(db, "markers", key)
            pipe["readings"] = self.reading_index(db, key)
            pipe["receipts"] = list_items(db, "receipts", key)
            return pipe

    def update_pipe_notes(self, pipe, expected, note):
        with self.transaction(write=True) as db:
            row = self.pipe_row(db, pipe, expected)
            data = {**read_fields(row), "notes": note}
            db.execute("UPDATE pipes SET data = ? WHERE id = ?", (json_text(data), pipe))
            return self.bump(db, pipe)

    @staticmethod
    def write_run(db, pipe, run):
        return write_item(db, "runs", pipe, identifier(), run.as_dict())

    def create_run(self, pipe, expected, run):
        with self.transaction(write=True) as db:
            self.pipe_row(db, pipe, expected)
            count_items(db, "runs", pipe, MAX_RUNS, "This survey already holds 12 inspection runs.")
            entry = self.write_run(db, pipe, run)
            return entry, self.bump(db, pipe)

    @staticmethod
    def write_capture(db, pipe, run_id, geometry, source):
        key = identifier()
        assets = [source.original, source.mask, source.working]
        Library.keep(db, assets)
        item = {"run_id": run_id, "geometry": geometry.as_dict(), "source": source.details()}
        db.execute(
            "INSERT INTO captures VALUES (?, ?, ?, ?, ?, ?, ?)",
            (key, pipe, run_id, source.original.key, source.mask.key if source.mask else None,
             source.working.key, json_text(item)),
        )
        return {"id": key, **item}

    def create_capture(self, pipe, expected, run_id, geometry, source):
        with self.transaction(write=True) as db:
            self.pipe_row(db, pipe, expected)
            single(db, "runs", run_id, pipe)
            count_items(db, "captures", pipe, MAX_CAPTURES, "This survey already holds 48 source photographs.")
            result = self.write_capture(db, pipe, run_id, geometry, source)
            return result, self.bump(db, pipe)

    def create_demo(self, label, pipe, prepared_runs):
        with self.transaction(write=True) as db:
            old = db.execute("SELECT pipe_id FROM demos WHERE label = ?", (label,)).fetchone()
            if old is not None:
                return old["pipe_id"], False
            key = self.new_pipe(db, pipe)
            for run, prepared in prepared_runs:
                created = self.write_run(db, key, run)
                for geo, source in prepared:
                    self.write_capture(db, key, created["id"], geo, source)
            db.execute("INSERT INTO demos VALUES (?, ?)", (label, key))
            self.bump(db, key)
        return key, True

    def import_kit(self, kit):
        with self.transaction(write=True) as db:
            if sum(len(shot.markers) for run in kit.runs for shot in run.captures) > MAX_MARKERS:
                raise InputError("The transferred survey exceeds the 150-marker limit.")
            key = self.new_pipe(db, kit.survey)
            for branch in kit.runs:
                run = self.write_run(db, key, branch.run)
                for shot in branch.captures:
                    created = self.write_capture(db, key, run["id"], shot.item, shot.imported)
                    for marker in shot.markers:
                        entry = {"capture_id": created["id"], **marker.as_dict()}
                        db.execute(
                            "INSERT INTO markers VALUES (?, ?, ?, ?)",
                            (identifier(), key, created["id"], json_text(entry)),
                        )
            self.bump(db, key)
        return self.get_pipe(key)

    def capture(self, pipe, key):
        with self.transaction() as db:
            return as_record(single(db, "captures", key, pipe))

    def add_marker(self, pipe, expected, capture, marker):
        with self.transaction(write=True) as db:
            self.pipe_row(db, pipe, expected)
            single(db, "captures", capture, pipe)
            count_items(db, "markers", pipe, MAX_MARKERS, "This survey already holds 150 source markers.")
            key = identifier()
            item = {"capture_id": capture, **marker}
            db.execute(
                "INSERT INTO markers VALUES (?, ?, ?, ?)",
                (key, pipe, capture, json_text(item)),
            )
            return {"id": key, **item}, self.bump(db, pipe)

    @staticmethod
    def reading_index(db, pipe):
        rows = db.execute(
            """
            SELECT readings.*, (SELECT data FROM decisions WHERE decisions.reading_id=readings.id
              ORDER BY ordinal DESC LIMIT 1) AS current_decision
            FROM readings WHERE pipe_id=? ORDER BY rowid DESC
            """, (pipe,)
        )
        result = []
        for row in rows:
            full = as_record(row)
            entry = {key: full[key] for key in (
                "id", "title", "operation", "created_at", "capture_ids", "run_ids", "summary", "source_revision"
            )}
            decision = row["current_decision"]
            entry["decision"] = json.loads(decision)["status"] if decision else "unreviewed"
            result.append(entry)
        return result

    def add_reading(self, pipe, expected, reading, assets):
        with self.transaction(write=True) as db:
            self.pipe_row(db, pipe, expected)
            count_items(db, "readings", pipe, MAX_RESULTS, "This survey already holds 160 saved readings.")
            for capture in reading["capture_ids"]:
                single(db, "captures", capture, pipe)
            for run in reading["run_ids"]:
                single(db, "runs", run, pipe)
            self.keep(db, assets)
            result = write_item(db, "readings", pipe, identifier(), reading)
            return result, self.bump(db, pipe)

    def reading(self, pipe, key):
        with self.transaction() as db:
            saved = as_record(single(db, "readings", key, pipe))
            saved["decisions"] = [
                as_record(row) for row in db.execute(
                    "SELECT * FROM decisions WHERE reading_id = ? ORDER BY ordinal", (key,)
                )
            ]
            return saved

    def add_decision(self, pipe, expected, reading, fields):
        status = member(fields.get("status"), ("confirmed", "needs-revisit", "excluded"), "Review decision")
        note = text_value(fields.get("note", ""), "Review note", 700, required=False)
        reviewer = text_value(fields.get("reviewer", ""), "Reviewer", 90)
        with self.transaction(write=True) as db:
            self.pipe_row(db, pipe, expected)
            single(db, "readings", reading, pipe)
            ordinal = db.execute(
                "SELECT COALESCE(MAX(ordinal), 0) + 1 FROM decisions WHERE reading_id = ?", (reading,)
            ).fetchone()[0]
            if ordinal > 100:
                raise InputError("This reading already has 100 review decisions.")
            key = identifier()
            entry = {"status": status, "note": note, "reviewer": reviewer, "created_at": now_iso(),
                     "ordinal": int(ordinal)}
            db.execute("INSERT INTO decisions VALUES (?, ?, ?, ?, ?)",
                       (key, pipe, reading, ordinal, json_text(entry)))
            return {"id": key, **entry}, self.bump(db, pipe)

    def save_receipt(self, pipe, expected, receipt, archive, reading=None):
        with self.transaction(write=True) as db:
            self.pipe_row(db, pipe, expected)
            if reading:
                single(db, "readings", reading, pipe)
            count_items(db, "receipts", pipe, MAX_RECEIPTS, "This survey already holds 120 receipts.")
            key = identifier()
            self.keep(db, [archive])
            printed = {**receipt, "file": archive.info(), "reading_id": reading, "created_at": now_iso()}
            db.execute("INSERT INTO receipts VALUES (?, ?, ?, ?, ?)",
                       (key, pipe, reading, archive.key, json_text(printed)))
            return {"id": key, **printed}, self.bump(db, pipe)

    def receipt(self, pipe, key):
        with self.transaction() as db:
            return as_record(single(db, "receipts", key, pipe))
