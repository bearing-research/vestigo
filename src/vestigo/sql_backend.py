"""SQL dialect seam for the artifact store: SQLite (personal mode) or Postgres.

What differs between the two lives here, so ``store.py`` keeps one
copy of its SQL: placeholder style (``?`` vs ``%s``), autoincrement, numeric
widths (Postgres ``REAL`` is single precision and ``INTEGER`` 32-bit, which
would truncate timestamps and overflow ``byte_size`` at 2 GiB), writer
serialization (:meth:`SqlDialect.begin_write`), and the integrity-error type.
The legacy-migration path (``PRAGMA``, ``sqlite_master``, ``rowid``) runs only on SQLite.

``LIKE`` is deliberately not unified: case-insensitive for ASCII on SQLite,
case-sensitive on Postgres. Callers needing case-insensitive prefix matching
should normalize explicitly. :class:`SqliteDialect` reproduces the store's
original behavior exactly.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import sqlite3
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol
from weakref import WeakSet, finalize

# Mirrors SQLite's busy timeout: a contended writer gives up, not blocks forever.
_LOCK_TIMEOUT_MS = 30_000
# What a schema= may be: an identifier Postgres takes quoted as it is (NAMEDATALEN 64).
_SCHEMA_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,62}")
# Open SQLite connections a dialect keeps between calls. A thread's calls nest two or three
# deep, and each idle connection holds file descriptors, so the bound is small.
_SQLITE_IDLE_CONNECTIONS = 8
# A forked process's copies of its parent's idle connections. SQLite forbids using one, so
# they are held here untouched for as long as the child runs.
_INHERITED_ACROSS_FORK: list[sqlite3.Connection] = []
_CONNECT_TIMEOUT_SECONDS = 10
# How long a SQLite open waits out another process making the same new file.
_WAL_RETRY_SECONDS = 30.0

# Worker threads that may call the store at once: the server sets anyio's default thread
# limiter to this, and every store offload and sync route borrows a token from it.
SERVER_THREAD_LIMIT = 40

# Per process: one connection per thread token plus the loop thread (startup, shutdown, notebook
# sessions), so a thread waits only for a token. Nested acquisition shares its thread's connection
# (``PostgresDialect.connect``).
_POOL_MIN_SIZE = 0
_POOL_MAX_SIZE = SERVER_THREAD_LIMIT + 1
# Without it an exhausted pool blocks forever.
_POOL_TIMEOUT_SECONDS = 30.0


logger = logging.getLogger(__name__)

# Characters that open a region where ``?`` is data, not a placeholder.
_SINGLE_QUOTE = "'"
_DOUBLE_QUOTE = '"'

# Column-type tokens that differ by engine; applied only to this package's own DDL.
# Order matters: the autoincrement rule must consume its INTEGER before the bare-INTEGER one.
_DDL_TYPE_REWRITES = (
    ("INTEGER PRIMARY KEY AUTOINCREMENT", "autoincrement_pk"),
    (r"\bREAL\b", "float_type"),
    (r"\bINTEGER\b", "integer_type"),
    (r"\bBLOB\b", "blob_type"),
)


def translate_placeholders(sql: str) -> str:
    """Rewrite qmark ``?`` placeholders to the pyformat ``%s`` style Postgres drivers expect.

    Placeholders convert only outside single-quoted literals, double-quoted
    identifiers and ``--``/``/* */`` comments, where a ``?`` is data. Every ``%`` is
    doubled, because the driver scans the whole string for substitutions.
    """
    return "".join(
        text.replace("%", "%%").replace("?", "%s") if is_code else text.replace("%", "%%")
        for text, is_code in _regions(sql)
    )


def _regions(sql: str) -> Iterator[tuple[str, bool]]:
    """Split ``sql`` into ``(text, is_code)`` runs.

    A run that is not code is a single-quoted literal, a double-quoted identifier or a
    ``--``/``/* */`` comment.
    """
    i = start = 0
    n = len(sql)
    while i < n:
        ch = sql[i]
        if ch == _SINGLE_QUOTE or ch == _DOUBLE_QUOTE:
            end = _scan_quoted(sql, i, ch)
        elif sql.startswith("--", i):
            end = sql.find("\n", i)
            end = n if end == -1 else end
        elif sql.startswith("/*", i):
            end = sql.find("*/", i + 2)
            end = n if end == -1 else end + 2
        else:
            i += 1
            continue
        if start < i:
            yield sql[start:i], True
        yield sql[i:end], False
        i = start = end
    if start < n:
        yield sql[start:], True


def _scan_quoted(sql: str, start: int, quote: str) -> int:
    """Return the index just past the quoted region opening at ``start``.

    A doubled quote is an escape, not a terminator. An unterminated region runs to
    the end, leaving the syntax error for the driver to report.
    """
    i = start + 1
    n = len(sql)
    while i < n:
        if sql[i] == quote:
            if i + 1 < n and sql[i + 1] == quote:
                i += 2
                continue
            return i + 1
        i += 1
    return n


def advisory_lock_id(key: str) -> int:
    """Map a lock key to the signed 64-bit integer Postgres advisory locks use.

    Computed here rather than with ``hashtext()``, whose output is not stable
    across Postgres major versions; a changed id would silently stop serializing writers.
    """
    digest = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big", signed=True)


# A value a statement binds.
type SqlValue = str | int | float | bytes | None


class StoreRow(Protocol):
    """A result row, by column name or position: ``sqlite3.Row`` or :class:`_Row`.

    ``keys`` and ``__getitem__`` make ``dict(row)`` work.
    """

    def __getitem__(self, key: str | int, /) -> Any: ...

    def keys(self) -> Iterable[str]: ...


class StoreCursor(Protocol):
    """What ``execute`` returns: the rows of a query, or a write's count."""

    def fetchone(self) -> StoreRow | None: ...

    def fetchall(self) -> Sequence[StoreRow]: ...

    @property
    def rowcount(self) -> int: ...

    def __iter__(self) -> Iterator[StoreRow]: ...


def one(cursor: StoreCursor) -> StoreRow:
    """The row a query returns without fail: an aggregate's, or one the transaction holds.

    Raises:
        LookupError: there is none, which the caller's lock or lease rules out.
    """
    row = cursor.fetchone()
    if row is None:
        raise LookupError("a query that returns a row returned none")
    return row


class StoreConnection(Protocol):
    """The connection surface ``store`` uses, shaped like ``sqlite3.Connection``.

    :class:`_PostgresConnection` adapts psycopg to it, so the store's call sites stay unchanged.
    """

    # Positional-only so sqlite3.Connection matches the protocol.
    def execute(self, sql: str, params: Sequence[SqlValue] = (), /) -> StoreCursor: ...

    def executescript(self, sql: str, /) -> object: ...

    def commit(self) -> None: ...

    def rollback(self) -> None: ...

    def close(self) -> None: ...


class SqlDialect(Protocol):
    """The parts of ``store`` that differ between databases.

    Each member has a concrete divergence behind it; everything else is portable SQL.
    """

    name: str

    def connect(self) -> StoreConnection:
        """Open a connection configured the way the store expects.

        Rows must be indexable by both column name and position.
        """
        ...

    def adapt_ddl(self, sql: str) -> str:
        """Rewrite column types in this package's own schema DDL."""
        ...

    @property
    def autoincrement_pk(self) -> str:
        """Column type for a synthetic, monotonically increasing primary key."""
        ...

    @property
    def float_type(self) -> str:
        """Column type for a 64-bit float (``REAL`` is single precision on Postgres)."""
        ...

    @property
    def integer_type(self) -> str:
        """Column type for a 64-bit integer (a 2 GiB ``byte_size`` overflows 32 bits)."""
        ...

    @property
    def blob_type(self) -> str:
        """Column type for opaque bytes (Postgres has no ``BLOB``)."""
        ...

    @property
    def integrity_error(self) -> type[Exception]:
        """Exception raised when a constraint is violated.

        The store catches it to make finalize idempotent, so it must be the driver's own type.
        """
        ...

    @property
    def operational_error(self) -> type[Exception]:
        """Exception raised when the database cannot take a write right now.

        Caught where a write is advisory (recording use), so a read never fails for want of it.
        """
        ...

    @property
    def rejectable_errors(self) -> tuple[type[Exception], ...]:
        """Errors a bulk copy attributes to one row rather than the whole run.

        Constraint violations, plus values a stricter engine rejects outright (e.g. a
        NUL byte in TEXT, reachable via executor logs or tag values).
        """
        ...

    @property
    def supports_legacy_migration(self) -> bool:
        """Whether pre-tenant-column databases can exist for this backend (only SQLite).

        Keeps ``sqlite_master``/``PRAGMA``/``rowid`` out of the Postgres path.
        """
        ...

    def column_exists(self, conn: StoreConnection, table: str, column: str) -> bool:
        """Whether ``table`` has ``column``.

        Migrations ask first because ``ADD COLUMN IF NOT EXISTS`` is not portable to SQLite.
        """
        ...

    def schema_exists(self, conn: StoreConnection, table: str = "artifact_versions") -> bool:
        """Whether ``table`` is already present.

        Lets ``_init_schema`` skip the global schema lock once the schema exists.
        """
        ...

    def close(self) -> None:
        """Release any resources the dialect holds. Idempotent."""
        ...

    def resync_autoincrement(self, conn: StoreConnection, table: str, column: str) -> None:
        """Point a synthetic key's generator past the largest existing value.

        Needed after inserts with explicit ids (migration): a Postgres ``BIGSERIAL``
        sequence does not advance on them and would collide. SQLite needs nothing.
        """
        ...

    def begin_write(self, conn: StoreConnection, key: str) -> None:
        """Open a transaction that serializes writers contending on ``key``.

        Opened by any write whose read-modify-write must not race: the store's version
        and name writes, the build store's lease and attempt writes, releases, and
        schema init. ``key`` names what the write contends on, so a backend can lock
        narrowly rather than globally.
        """
        ...

    def server_time(self, conn: StoreConnection) -> float:
        """Seconds since the epoch by the database's clock, read now on *conn*: one clock
        for every host deciding whether a lease has lapsed. SQLite's is the host's own,
        as one database file is one host's."""
        ...

    def share_write(self, conn: StoreConnection, key: str) -> None:
        """Hold ``key`` shared until the transaction ends, as its first lock: any number
        of writers share it, and a :meth:`begin_write` on ``key`` waits for them all, as
        they wait for it. How a sweep keeps the writers that create holds out of a batch;
        a backend whose ``begin_write`` locks globally (SQLite) needs nothing.
        """
        ...

    def execute_ddl(self, conn: StoreConnection, script: str) -> None:
        """Run *script*, this package's schema DDL or a consumer's, inside the open
        transaction, which it never commits: under :meth:`begin_write`, the lock holds
        from a re-check to the commit. ``executescript`` cannot stand in on SQLite, where
        it commits whatever is open first."""
        ...


class _SqliteConnection:
    """One checkout of a pooled SQLite connection: the :class:`StoreConnection` surface.

    A use after :meth:`close` raises, as on a closed ``sqlite3.Connection``: the raw
    connection may be another caller's by then.
    """

    __slots__ = ("_cursors", "_dialect", "_raw")

    def __init__(self, dialect: SqliteDialect, raw: sqlite3.Connection) -> None:
        self._dialect = dialect
        self._raw: sqlite3.Connection | None = raw
        self._cursors: WeakSet[sqlite3.Cursor] = WeakSet()

    def _checked(self) -> sqlite3.Connection:
        if self._raw is None:
            raise sqlite3.ProgrammingError("Cannot operate on a closed database.")
        return self._raw

    def execute(self, sql: str, params: Sequence[SqlValue] = (), /) -> sqlite3.Cursor:
        cursor = self._checked().execute(sql, params)
        self._cursors.add(cursor)
        return cursor

    def executescript(self, sql: str, /) -> object:
        return self._checked().executescript(sql)

    def commit(self) -> None:
        self._checked().commit()

    def rollback(self) -> None:
        self._checked().rollback()

    def close(self) -> None:
        """Hand the connection back for the next call. Idempotent."""
        raw = self._raw
        if raw is None:
            return
        self._raw = None
        # A cursor read part way keeps its statement's snapshot open, which the next
        # caller's reads on this connection would share.
        for cursor in list(self._cursors):
            cursor.close()
        self._dialect._release(raw)

    def __getattr__(self, name: str) -> Any:
        # ``sqlite3.Connection``'s other attributes, to read or call (``in_transaction``,
        # ``executemany``); a cursor made through one is the caller's to finish.
        return getattr(self._checked(), name)


class _IdleConnections:
    """The open connections a :class:`SqliteDialect` holds between calls.

    No lock: a list's ``pop`` and ``append`` are atomic, and a lock held by another
    thread at a fork would stay held in the child for good.
    """

    __slots__ = ("closed", "connections", "pid")

    def __init__(self) -> None:
        self.connections: list[sqlite3.Connection] = []
        # The process that opened them.
        self.pid = os.getpid()
        self.closed = False

    def take(self) -> sqlite3.Connection | None:
        if self.pid != os.getpid():
            inherited, self.connections = self.connections, []
            _INHERITED_ACROSS_FORK.extend(inherited)
            self.pid = os.getpid()
        try:
            return self.connections.pop()
        except IndexError:
            return None

    def give(self, raw: sqlite3.Connection) -> bool:
        """Keep *raw*, unless closed, full, or it is another process's."""
        if (
            self.closed
            or self.pid != os.getpid()
            or len(self.connections) >= _SQLITE_IDLE_CONNECTIONS
        ):
            return False
        self.connections.append(raw)
        if self.closed:
            # A close ran between the check and the append.
            self.close()
        return True

    def close(self) -> None:
        """Close them and keep none from now on. Also the dialect's finalizer, so a
        call made later in interpreter shutdown closes its own."""
        self.closed = True
        if self.pid != os.getpid():
            _INHERITED_ACROSS_FORK.extend(self.connections)
            self.connections = []
            return
        while True:
            try:
                self.connections.pop().close()
            except IndexError:
                return


class SqliteDialect:
    """SQLite dialect: the store's PRAGMAs, row factory, timeout and ``BEGIN IMMEDIATE``.

    Opening a connection costs more than most of the store's queries (a database nobody
    else has open maps its WAL anew each time), so :meth:`connect` reuses the connections
    earlier calls closed, up to ``_SQLITE_IDLE_CONNECTIONS`` of them. They are closed by
    :meth:`close`, or when the dialect is collected or the process exits.

    A reused connection is reset only as far as the store changes one: its transaction,
    the cursors ``execute`` returned, its busy handler. A caller that changes anything
    else on a connection (another PRAGMA, a temporary table) puts it back before closing.
    """

    name = "sqlite"

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._idle = _IdleConnections()
        finalize(self, self._idle.close)

    def connect(self) -> StoreConnection:
        """An open connection, each call its own: a nested call's is independent of the
        outer's. Handed across threads (acquired on one, closed on another) as on
        Postgres; never used from two at once."""
        raw = self._idle.take()
        return _SqliteConnection(self, raw if raw is not None else self._open())

    def _open(self) -> sqlite3.Connection:
        conn = sqlite3.connect(
            str(self.db_path), timeout=_LOCK_TIMEOUT_MS / 1000, check_same_thread=False
        )
        try:
            deadline = time.monotonic() + _WAL_RETRY_SECONDS
            while True:
                try:
                    conn.execute("PRAGMA journal_mode=WAL")
                    break
                except sqlite3.OperationalError as exc:
                    # On a file another process is still making, the switch fails at once
                    # with SQLITE_BUSY, without the busy handler.
                    if str(exc) != "database is locked" or time.monotonic() >= deadline:
                        raise
                    time.sleep(0.01)
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA foreign_keys=ON")
        except BaseException:
            conn.close()
            raise
        conn.row_factory = sqlite3.Row
        return conn

    def _release(self, raw: sqlite3.Connection) -> None:
        """Keep a closed checkout's connection for the next, as a new one would be: no
        open transaction, the busy handler on."""
        try:
            if raw.in_transaction:
                raw.rollback()
            # A caller may have turned it off (``ArtifactStore._note_use``).
            raw.execute(f"PRAGMA busy_timeout = {_LOCK_TIMEOUT_MS}").close()
        except sqlite3.Error as exc:
            # A close has never raised; the connection is closed instead of kept.
            logger.debug("a SQLite connection could not be reset for reuse: %s", exc)
            raw.close()
            return
        if not self._idle.give(raw):
            raw.close()

    def adapt_ddl(self, sql: str) -> str:
        return sql

    @property
    def autoincrement_pk(self) -> str:
        return "INTEGER PRIMARY KEY AUTOINCREMENT"

    @property
    def float_type(self) -> str:
        # SQLite REAL is an IEEE 754 double.
        return "REAL"

    @property
    def integer_type(self) -> str:
        # SQLite INTEGER widens to 8 bytes as needed.
        return "INTEGER"

    @property
    def blob_type(self) -> str:
        return "BLOB"

    @property
    def integrity_error(self) -> type[Exception]:
        return sqlite3.IntegrityError

    @property
    def operational_error(self) -> type[Exception]:
        return sqlite3.OperationalError

    @property
    def rejectable_errors(self) -> tuple[type[Exception], ...]:
        return (sqlite3.IntegrityError, sqlite3.DataError)

    @property
    def supports_legacy_migration(self) -> bool:
        return True

    def column_exists(self, conn: StoreConnection, table: str, column: str) -> bool:
        # PRAGMA takes no bind parameters; every caller passes a literal table name.
        rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
        return any(row["name"] == column for row in rows)

    def schema_exists(self, conn: StoreConnection, table: str = "artifact_versions") -> bool:
        row = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name = ?", (table,)
        ).fetchone()
        return row is not None

    def close(self) -> None:
        # Later calls still work, each on a connection of its own that its close closes.
        self._idle.close()

    def resync_autoincrement(self, conn: StoreConnection, table: str, column: str) -> None:
        # SQLite derives the next rowid from the table; no sequence to drift.
        return

    def begin_write(self, conn: StoreConnection, key: str) -> None:
        # SQLite locks the whole file, so the key is unused.
        conn.execute("BEGIN IMMEDIATE")

    def server_time(self, conn: StoreConnection) -> float:
        return time.time()

    def share_write(self, conn: StoreConnection, key: str) -> None:
        # The writer's own begin_write takes the whole file, which a begin_write on any
        # key already waits for.
        return

    def execute_ddl(self, conn: StoreConnection, script: str) -> None:
        # Statement by statement, cut where SQLite's own tokenizer says one ends: a ``;``
        # in a comment, a string or a trigger's body does not end it.
        statement = ""
        for piece in script.split(";"):
            statement += piece + ";"
            if sqlite3.complete_statement(statement):
                conn.execute(statement)
                statement = ""
        if not statement.strip(" \t\n;"):
            return
        # A trailing ``--`` comment swallows the ``;`` put after it; on a line of its own
        # one ends the script as ``executescript`` would. Only an unended trigger or
        # string is left incomplete.
        statement += "\n;"
        if not sqlite3.complete_statement(statement):
            raise ValueError(f"an incomplete statement ends the script: {statement!r}")
        conn.execute(statement)


class _Row(Mapping):
    """A psycopg row that behaves like ``sqlite3.Row``.

    Supports ``row["col"]``, ``row[0]`` and ``row[1:3]``; implementing ``Mapping`` makes
    ``dict(row)`` work. Like ``sqlite3.Row`` it hashes, and equals only a row with the
    same columns and values, never a dict.
    """

    __slots__ = ("_columns", "_values")

    def __init__(self, columns: tuple[str, ...], values: tuple[Any, ...]) -> None:
        self._columns = columns
        self._values = values

    def __getitem__(self, key: str | int | slice) -> Any:
        if isinstance(key, int | slice):
            return self._values[key]
        try:
            return self._values[self._columns.index(key)]
        except ValueError:
            # Mapping's get() and __contains__ catch only KeyError.
            raise KeyError(key) from None

    def __iter__(self):
        return iter(self._columns)

    def __len__(self) -> int:
        return len(self._columns)

    # Mapping's would make a row unhashable and equal to a dict of its items.
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, _Row):
            return NotImplemented
        return (self._columns, self._values) == (other._columns, other._values)

    def __hash__(self) -> int:
        return hash((self._columns, self._values))

    def __repr__(self) -> str:
        return f"_Row({dict(zip(self._columns, self._values, strict=True))!r})"


def _row_factory(cursor: Any) -> Any:
    """psycopg row factory producing :class:`_Row`."""
    description = cursor.description
    if description is None:
        return lambda values: values
    columns = tuple(column.name for column in description)
    return lambda values: _Row(columns, tuple(values))


# Command tags of statements that leave no row uncommitted; anything else counts as a write.
# A ``SELECT`` can still write or lock: ``_holds_transaction_state``.
_READ_TAGS = frozenset({"SELECT", "SHOW", "EXPLAIN", "SET", "SAVEPOINT", "RELEASE", "ROLLBACK"})

# What makes a statement tagged ``SELECT`` hold something its transaction's end releases.
_TRANSACTION_STATE_WORDS = re.compile(
    r"\b(?:INSERT|UPDATE|DELETE|MERGE|SHARE|pg_(?:try_)?advisory_xact_lock(?:_shared)?)\b",
    re.IGNORECASE,
)


def _holds_transaction_state(sql: str) -> bool:
    """Whether a statement the server tagged ``SELECT`` wrote or locked.

    A data-modifying CTE (``WITH w AS (INSERT ...) SELECT ...``), ``FOR UPDATE`` or
    ``FOR SHARE``, or a transaction-scoped advisory lock (``begin_write``). Words inside
    literals and comments do not count.
    """
    if _TRANSACTION_STATE_WORDS.search(sql) is None:
        return False
    code = " ".join(text for text, is_code in _regions(sql) if is_code)
    return _TRANSACTION_STATE_WORDS.search(code) is not None


class _Lease:
    """A thread's checked-out raw connection, with how many wrappers hold it.

    ``dirty`` is whether a write ran or a transaction-scoped lock was taken since the
    last commit or rollback, and ``dirtied_at`` the nesting level of the wrapper that
    did it first. Wrappers on any thread release through this record, so a close from
    another thread still returns the connection; ``lock`` keeps that close from racing
    the owner's on ``depth``.
    """

    __slots__ = ("depth", "dirtied_at", "dirty", "lock", "raw")

    def __init__(self, raw: Any) -> None:
        self.raw = raw
        self.depth = 1
        self.dirty = False
        self.dirtied_at = 0
        self.lock = threading.Lock()

    def mark_dirty(self, level: int) -> None:
        if not self.dirty:
            self.dirty = True
            self.dirtied_at = level

    def mark_clean(self) -> None:
        self.dirty = False
        self.dirtied_at = 0


class _PostgresConnection:
    """Adapts a psycopg connection to the surface the store expects.

    ``execute`` translates qmark to pyformat; ``executescript`` (absent in psycopg)
    runs the store's own multi-statement DDL. Usable as a context manager; one
    dropped without ``close()`` releases itself when collected, with a warning. Once
    closed it raises ``RuntimeError`` on use, where ``sqlite3`` raises its own error: the
    raw connection may be another thread's by then.
    """

    def __init__(self, lease: _Lease, release: Callable[[_Lease, int], None], level: int) -> None:
        self._lease = lease
        self._inner = lease.raw
        self._release = release
        # 1 for the thread's outermost wrapper, one more for each nested one.
        self._level = level
        self._closed = False

    def _raw(self) -> Any:
        if self._closed:
            raise RuntimeError("this artifact-store connection is closed")
        return self._inner

    def execute(self, sql: str, params: Sequence[SqlValue] = ()) -> StoreCursor:
        cursor = self._raw().execute(translate_placeholders(sql), params)
        # The server's command tag says what ran; only a SELECT's text is looked at.
        tag = (cursor.statusmessage or "").split(" ", 1)[0]
        if tag not in _READ_TAGS or (tag == "SELECT" and _holds_transaction_state(sql)):
            self._lease.mark_dirty(self._level)
        return cursor

    def executescript(self, sql: str) -> Any:
        raw = self._raw()
        # No parameters, so skip translate_placeholders' percent-escaping.
        self._lease.mark_dirty(self._level)
        return raw.execute(sql)

    def commit(self) -> None:
        self._raw().commit()
        self._lease.mark_clean()

    def rollback(self) -> None:
        self._raw().rollback()
        self._lease.mark_clean()

    def close(self) -> None:
        """Return the connection to the pool rather than closing it.

        Guarded against a double release, which would hand one connection to two threads.
        """
        if self._closed:
            return
        self._closed = True
        self._release(self._lease, self._level)

    def __enter__(self) -> _PostgresConnection:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        # Unreleased, the thread would keep this connection and its open transaction
        # for the life of the process.
        if getattr(self, "_closed", True):
            return
        logger.warning("an artifact-store connection was dropped without close(); releasing it")
        self.close()


def _refuse_nesting(lease: _Lease) -> None:
    """Raise if a nested wrapper on ``lease`` could decide what its outer holds."""
    from psycopg.pq import TransactionStatus

    status = lease.raw.info.transaction_status
    if status == TransactionStatus.INERROR:
        raise RuntimeError(
            "this thread's artifact-store connection is in a failed transaction; "
            "roll it back or close it before acquiring another"
        )
    if lease.dirty and status == TransactionStatus.INTRANS:
        raise RuntimeError(
            "this thread's artifact-store connection has uncommitted writes or a "
            "transaction-scoped lock; commit or roll back before acquiring a nested connection"
        )


class PostgresDialect:
    """Postgres backing for the artifact store (requires the ``postgres`` extra).

    ``schema`` puts the ledger's tables in that schema, which must exist, rather than
    wherever the connection's ``search_path`` points: every connection searches it alone.
    A name of letters, digits and underscores, case kept. Only the tables move: stores
    in two schemas need their own artifact directory or blob prefix, since blob keys are
    ``id@v=N``. Advisory locks are per database, so they also share lock keys, which keeps
    the keys one store's processes take the same whether they name ``public`` or not.
    """

    name = "postgres"

    def __init__(
        self, dsn: str, *, max_size: int = _POOL_MAX_SIZE, schema: str | None = None
    ) -> None:
        # Nothing libpq's options would split (whitespace) or the quoting would end.
        if schema is not None and (
            not _SCHEMA_NAME.fullmatch(schema) or schema.lower().startswith("pg_")
        ):
            raise ValueError(
                f"schema must be letters, digits and underscores, not starting with a digit "
                f"or pg_ (Postgres's own), at most 63 characters: {schema!r}"
            )
        self.dsn = dsn
        self.max_size = max_size
        self.schema = schema
        self._pool: Any = None
        self._pool_lock = threading.Lock()
        self._closed = False
        # Per-thread ``_Lease`` for re-entrant acquisition.
        self._local = threading.local()

    def _get_pool(self) -> Any:
        """Build the pool on first use, so constructing a dialect opens no sockets."""
        if self._closed:
            raise RuntimeError(
                "PostgresDialect is closed. Reopening on demand would defeat "
                "the connection bound that close() exists to enforce, so this "
                "raises instead of quietly building a second pool."
            )
        if self._pool is None:
            with self._pool_lock:
                if self._pool is None:
                    from psycopg_pool import ConnectionPool

                    # ``pg_advisory_xact_lock`` waits forever, so a node stalled holding a
                    # lock (paused container, "idle in transaction") would hang every other
                    # node. No ``statement_timeout``: it would break slow maintenance like
                    # ``garbage_collect``.
                    # ``check`` costs an empty round trip per checkout; without it every
                    # connection idle across a server restart fails once in a store call.
                    pool = ConnectionPool(
                        self.dsn,
                        min_size=_POOL_MIN_SIZE,
                        max_size=self.max_size,
                        timeout=_POOL_TIMEOUT_SECONDS,
                        check=ConnectionPool.check_connection,
                        kwargs={
                            "row_factory": _row_factory,
                            "connect_timeout": _CONNECT_TIMEOUT_SECONDS,
                            "options": self._options(),
                        },
                        open=True,
                    )
                    # Published only once checked: another thread would otherwise take
                    # connections searching a schema that is not there.
                    try:
                        if self.schema is not None:
                            self._require_schema(pool)
                    except BaseException:
                        pool.close()
                        raise
                    self._pool = pool
        return self._pool

    def _require_schema(self, pool: Any) -> None:
        """Refuse a ``schema`` this role cannot use, before DDL fails with no name in it.

        Postgres leaves a schema the role has no ``USAGE`` on out of the search path, as
        it does one that is not there, so the catalog says which.
        """
        with pool.connection() as raw:
            row = raw.execute(
                "SELECT current_schema() AS name, EXISTS (SELECT 1 FROM pg_catalog.pg_namespace "
                "WHERE nspname = %s) AS present",
                (self.schema,),
            ).fetchone()
        if row["name"] is not None:
            return
        if row["present"]:
            raise ValueError(
                f"schema {self.schema!r} exists, but this role cannot use it: "
                f'GRANT USAGE, CREATE ON SCHEMA "{self.schema}"'
            )
        raise ValueError(
            f"schema {self.schema!r} does not exist; create it first "
            f'(CREATE SCHEMA "{self.schema}"), quoted to keep its case'
        )

    def _options(self) -> str:
        """The server settings every connection starts with; they replace the DSN's own."""
        options = f"-c lock_timeout={_LOCK_TIMEOUT_MS}"
        if self.schema is not None:
            # Quoted, so the name keeps its case.
            options += f' -c search_path="{self.schema}"'
        return options

    def connect(self) -> StoreConnection:
        """Take a pooled connection, re-entrantly per thread.

        A thread already holding one gets it back, and it returns to the pool only
        when the outermost holder closes it. The store acquires nested connections in
        several places, so without this a bounded pool deadlocks.

        A nested call joins the outer transaction, so its commit or rollback would decide
        the outer's uncommitted writes and end its locks (SQLite's independent connections
        cannot). It is refused while the outer holds a write it has not committed or rolled
        back, or a transaction-scoped lock (``begin_write``, ``FOR UPDATE``), and while the
        outer transaction has failed, where no statement could run anyway.

        Raises:
            RuntimeError: the thread's connection has uncommitted writes, a lock, or a
                failed transaction.
        """
        lease = getattr(self._local, "lease", None)
        if lease is not None:
            with lease.lock:
                if lease.depth > 0:
                    _refuse_nesting(lease)
                    lease.depth += 1
                    return _PostgresConnection(lease, self._release, lease.depth)

        lease = _Lease(self._get_pool().getconn())
        self._local.lease = lease
        return _PostgresConnection(lease, self._release, 1)

    def _release(self, lease: _Lease, level: int) -> None:
        with lease.lock:
            lease.depth -= 1
            if lease.depth > 0:
                self._end_nested(lease, level)
                return

        raw = lease.raw
        if getattr(self._local, "lease", None) is lease:
            self._local.lease = None

        pool = self._pool
        if self._closed or pool is None:
            # Pool disposed while checked out: putconn would rebuild a pool and reject this
            # connection as foreign.
            raw.close()
            return

        # Every read leaves a transaction open (psycopg begins one implicitly). The pool would
        # roll it back too, but with a WARNING per returned connection.
        import psycopg
        from psycopg.pq import TransactionStatus

        if raw.info.transaction_status in (TransactionStatus.INTRANS, TransactionStatus.INERROR):
            try:
                raw.rollback()
            except psycopg.Error as exc:
                # putconn discards a connection it cannot reset.
                logger.debug("rolling back a returned connection failed: %s", exc)
        pool.putconn(raw)

    @staticmethod
    def _end_nested(lease: _Lease, level: int) -> None:
        """Roll back what a nested wrapper at *level* took and left uncommitted.

        It began on a transaction holding no write or lock (_refuse_nesting). One that
        ends without committing (an idempotent return, a raise after begin_write) would
        leave its lock or write on the outer's transaction until that ends; only the
        outer's reads go with it. A write the outer made meanwhile stays the outer's.
        """
        import psycopg
        from psycopg.pq import TransactionStatus

        failed = lease.raw.info.transaction_status == TransactionStatus.INERROR
        if not failed and not (lease.dirty and lease.dirtied_at >= level):
            return
        try:
            lease.raw.rollback()
        except psycopg.Error as exc:
            # The connection is gone; the caller's own error is the one to raise.
            logger.warning("rolling back a nested connection's transaction failed: %s", exc)
        lease.mark_clean()

    def close(self) -> None:
        """Dispose the pool. Terminal: a closed dialect will not reopen.

        An unclosed pool leaks its worker threads and raises at interpreter shutdown.
        """
        with self._pool_lock:
            self._closed = True
            if self._pool is not None:
                self._pool.close()
                self._pool = None

    # Both ask the schema unqualified DDL creates in, not every schema on the search path.
    def column_exists(self, conn: StoreConnection, table: str, column: str) -> bool:
        row = conn.execute(
            "SELECT 1 FROM information_schema.columns "
            "WHERE table_schema = current_schema() AND table_name = ? AND column_name = ?",
            (table, column),
        ).fetchone()
        return row is not None

    def schema_exists(self, conn: StoreConnection, table: str = "artifact_versions") -> bool:
        row = conn.execute(
            "SELECT 1 FROM pg_catalog.pg_tables "
            "WHERE schemaname = current_schema() AND tablename = ?",
            (table,),
        ).fetchone()
        return row is not None

    def adapt_ddl(self, sql: str) -> str:
        for pattern, attribute in _DDL_TYPE_REWRITES:
            sql = re.sub(pattern, getattr(self, attribute), sql)
        return sql

    @property
    def autoincrement_pk(self) -> str:
        return "BIGSERIAL PRIMARY KEY"

    @property
    def float_type(self) -> str:
        # Postgres REAL is single precision: too coarse for sub-second time.time() values.
        return "DOUBLE PRECISION"

    @property
    def integer_type(self) -> str:
        # Postgres INTEGER is int4; byte_size reaches 2 GiB.
        return "BIGINT"

    @property
    def blob_type(self) -> str:
        return "BYTEA"

    @property
    def integrity_error(self) -> type[Exception]:
        import psycopg

        return psycopg.IntegrityError

    @property
    def operational_error(self) -> type[Exception]:
        import psycopg

        return psycopg.OperationalError

    @property
    def rejectable_errors(self) -> tuple[type[Exception], ...]:
        import psycopg

        return (psycopg.IntegrityError, psycopg.DataError)

    @property
    def supports_legacy_migration(self) -> bool:
        return False

    def resync_autoincrement(self, conn: StoreConnection, table: str, column: str) -> None:
        # is_called=false so the next nextval() returns exactly this value; coalesce starts an
        # empty table at 1.
        conn.execute(
            f"SELECT setval(pg_get_serial_sequence('{table}', '{column}'), "  # noqa: S608
            f"COALESCE((SELECT MAX({column}) FROM {table}), 0) + 1, false)"  # noqa: S608
        )

    def begin_write(self, conn: StoreConnection, key: str) -> None:
        """Serialize writers with a transaction-scoped advisory lock keyed on ``key``.

        Preferred over ``SERIALIZABLE``: no retry loop, released at commit or rollback,
        and keyed so unrelated artifacts do not queue. Until then the thread can take no
        nested connection, whose commit or rollback would release the lock.

        It is weaker than SQLite's whole-file lock: ``finalize_canonical_together`` can
        still race writers on other ids sharing a provenance hash, which
        ``idx_tenant_provenance_unique`` rejects and the caller resolves by catching
        :attr:`integrity_error`.
        """
        conn.execute("SELECT pg_advisory_xact_lock(?)", (advisory_lock_id(key),))

    def server_time(self, conn: StoreConnection) -> float:
        # clock_timestamp(), not now(): now() is the transaction's start, which can
        # precede the wait for a lock the reading is meant to follow.
        row = one(conn.execute("SELECT EXTRACT(EPOCH FROM clock_timestamp())::float8 AS now"))
        return float(row["now"])

    def share_write(self, conn: StoreConnection, key: str) -> None:
        conn.execute("SELECT pg_advisory_xact_lock_shared(?)", (advisory_lock_id(key),))

    def execute_ddl(self, conn: StoreConnection, script: str) -> None:
        # psycopg runs the whole script in the open transaction.
        conn.executescript(self.adapt_ddl(script))


def create_tables(dialect: SqlDialect, table: str, ddl: str) -> None:
    """Create a consumer's own tables beside the ledger's, once per database.

    ``table`` is the one whose presence means ``ddl`` already ran, on either backend.
    CREATE TABLE IF NOT EXISTS races in Postgres when every node runs this at startup, and
    DDL on SQLite can fail another process's statement mid-step, so creation runs under a
    lock keyed on the table (SQLite's is the file's write lock), and ``table`` is looked
    for again under it: ``ddl`` runs once per database.
    """
    conn = dialect.connect()
    try:
        if dialect.schema_exists(conn, table):
            return
        dialect.begin_write(conn, f"vestigo/schema/{table}")
        # Another process may have created it while this one waited for the lock.
        if not dialect.schema_exists(conn, table):
            dialect.execute_ddl(conn, ddl)
        conn.commit()
    finally:
        conn.close()
