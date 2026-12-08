"""Two writers raced on Postgres: the first paused at a lock, the second run until it waits."""

from __future__ import annotations

import inspect
import threading
import time
from collections.abc import Callable
from typing import Any

from vestigo.store import ArtifactStore


def until_it_waits(store: ArtifactStore, thread: threading.Thread) -> None:
    """Return once *thread* waits on a lock another session holds, or has ended."""
    probe = store._get_connection()
    deadline = time.monotonic() + 30
    try:
        while thread.is_alive():
            assert time.monotonic() < deadline, "it never came to wait on the lock"
            row = probe.execute("SELECT count(*) AS n FROM pg_locks WHERE NOT granted").fetchone()
            probe.commit()
            if row["n"]:
                return
            thread.join(timeout=0.05)
    finally:
        probe.close()


class _PausingConnection:
    """A store connection whose *pause* runs before the statements it executes."""

    def __init__(self, conn: Any, pause: Callable[[str, tuple], None]) -> None:
        self._conn, self._pause = conn, pause

    def execute(self, sql: str, params: tuple = ()) -> Any:
        self._pause(sql, tuple(params))
        return self._conn.execute(sql, params)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._conn, name)


def first_paused(
    store: ArtifactStore,
    monkeypatch: Any,
    first: Callable[[], object],
    second: Callable[[], object],
    *,
    after: str | None = None,
    before: Callable[[str, tuple], bool] | None = None,
) -> dict[str, BaseException]:
    """Run *first* until its first call of ``ArtifactStore.<after>`` returns, or until
    it is about to execute a statement *before* matches; then *second* until it waits
    on a lock or ends; then let *first* go. What each raised, by "first" and "second"."""
    paused, go = threading.Event(), threading.Event()
    errors: dict[str, BaseException] = {}
    threads: dict[str, threading.Thread] = {}

    def pause() -> None:
        if threading.current_thread() is threads["first"] and not paused.is_set():
            paused.set()
            go.wait(30)

    if after is not None:
        static = isinstance(inspect.getattr_static(ArtifactStore, after), staticmethod)
        original = getattr(ArtifactStore, after)

        def pausing(*args):
            result = original(*args)
            pause()
            return result

        monkeypatch.setattr(ArtifactStore, after, staticmethod(pausing) if static else pausing)
    if before is not None:
        connect = ArtifactStore._get_connection

        def pause_before(sql: str, params: tuple) -> None:
            if before(sql, params):
                pause()

        def pausing_connection(self):
            return _PausingConnection(connect(self), pause_before)

        monkeypatch.setattr(ArtifactStore, "_get_connection", pausing_connection)

    def run(name: str, call: Callable[[], object]) -> None:
        try:
            call()
        except BaseException as exc:  # noqa: BLE001
            errors[name] = exc

    threads.update(
        (name, threading.Thread(target=run, args=(name, call)))
        for name, call in (("first", first), ("second", second))
    )
    try:
        threads["first"].start()
        assert paused.wait(30)
        threads["second"].start()
        until_it_waits(store, threads["second"])
    finally:
        go.set()
        for thread in threads.values():
            thread.join(60)
        monkeypatch.undo()
    return errors
