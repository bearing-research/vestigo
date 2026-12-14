# The ledger

vestigo records what a computation produced and how. It does not run anything. A
caller computes a result, stores it as an immutable version keyed by its provenance,
and finds it again by that key. A long computation is a build. Its workers hold
leased attempts, and they publish results as releases that are accepted only while
the worker still holds its lease.

```bash
uv add vestigo             # no dependencies beyond the stdlib
uv add "vestigo[postgres]" # PostgreSQL metadata; [s3], [gcs], [azure] for each blob backend
```

Three runnable scripts go with this guide, and the suite runs them
(`tests/test_examples.py`):

- [`examples/ledger/cache.py`](../examples/ledger/cache.py): dedup by provenance,
  names, lineage;
- [`examples/ledger/releases.py`](../examples/ledger/releases.py): a build with
  checkpoints, a stalled worker fenced by a resume, a head moved with compare-and-set,
  a final release;
- [`examples/ledger/revert.py`](../examples/ledger/revert.py): two outputs reverted
  together under a final release, and a revert another writer overtakes.

For PyTorch training, [`vestigo.torch`](torch.md) builds all of this into
torch-checkpointing.

## Open a ledger

```python
from pathlib import Path
from vestigo.build_store import BuildStore
from vestigo.releases import ReleaseStore
from vestigo.store import ArtifactStore, StagedVersion

store = ArtifactStore(Path("ledger"))  # SQLite and local bytes under ledger/
builds = BuildStore(store.db_path, dialect=store.dialect)
releases = ReleaseStore(store, builds)
...
store.close()
```

The three share one database. For several machines, put the metadata on Postgres and
the bytes in an object store:

```python
from vestigo.blob_store import BlobSettings, S3BlobStore
from vestigo.sql_backend import PostgresDialect

store = ArtifactStore(
    Path("ledger"),
    blob_store=S3BlobStore.from_settings(
        BlobSettings(s3_region="us-east-1"), "my-bucket", "artifacts"
    ),
    dialect=PostgresDialect("postgresql://user@db/ledger"),
)
```

To keep the ledger's tables apart from a database's other tables, create a schema for
them and pass it: `PostgresDialect(dsn, schema="ledger")`. Every connection then searches
that schema alone, in place of the DSN's own `options`, which vestigo replaces with its
lock timeout. A schema that does not exist is refused on the first connection. Only the
tables move: two ledgers in one database each need their own artifact directory or blob
prefix, since blob keys are `id@v=N`. They also share advisory lock keys, so a writer in
one may wait for a writer in the other although their rows are apart.

`GCSBlobStore` and `AzureBlobStore` take the same arguments. A `BlobSettings` field
left unset falls back to the provider's ambient credentials.

Artifact URIs look like `vestigo://artifact/<id>@v=<n>`. A consumer that wants its own
scheme calls `vestigo.uris.set_uri_scheme` once at import; Strata uses `strata`. The
scheme is written into stored rows, so keep it fixed for a store.

## Store a result

A version is created `building`, gets its bytes, and is finalized `ready`:

```python
from vestigo.provenance import TransformSpec, compute_provenance_hash

spec = TransformSpec("normalize@v1", {"lowercase": True}, [])
key = compute_provenance_hash([source.provenance_hash], spec)

hit = store.find_by_provenance(key)
if hit is None:
    version = store.create_artifact("clean", key, spec, input_versions={...})
    store.write_blob("clean", version, data)
    hit = store.finalize_artifact("clean", version, "{}", None, len(data))
```

- **The key** hashes the transform spec with the provenance of each input. The same
  spec over the same inputs is the same key, wherever and whenever it runs. Bytes play
  no part in it. Two inputs that hold the same bytes but came from different places
  give different keys, which is what `cache.py`'s third command shows.
- **An id holds versions.** Each `create_artifact` adds the next version (1, 2, ...).
  A number is never handed out twice: a rebuild after a delete is numbered past the
  deleted version, so an edge, a review or a link naming `id@v=N` never comes to mean
  other bytes here. An import keeps the number its source store gave it.
  `get_latest_version(id)` is the id's current value, its newest `ready` one.
- **A finalize with no bytes stored** raises `ValueError` and leaves the row
  `building`, so a lost upload is never served as a hit. With `content_sha256` given it
  costs one existence check on the blob store; without it, the bytes are hashed anyway.
- **A write that fails** should be marked with `fail_artifact`; until then the row
  stays `building`. `cleanup_failed(max_age_seconds=)` deletes failed rows, in batches that each commit on their own.
  `sweep_zombie_builds` fails every `building` row older than its cutoff, except the
  rows of a build whose lease is live (its target, its releases' outputs, its
  computation's rows), so run it only where no writer without a lease can hold a row
  that long.
- **When two ids finalize the same key,** the later one is marked `superseded`: it
  reads the first one's bytes and keeps its own id and version.
- **Equal bytes are stored once.** A version becoming `ready` (`finalize_artifact`,
  `finalize_canonical_together`, a release's acceptance) whose bytes, by `content_sha256`
  and `byte_size`, another version of its tenant already stores (a non-minted `ready` or
  `superseded` one) reads them under that one's blob key, and its own copy is deleted
  after the commit; outputs of one call share among themselves too. A forced rerun and
  two outputs holding one object cost no second copy. Nothing else is shared: each
  version keeps its own lineage, retention and last use, and keeps no other version
  alive. The bytes go with the last version reading them, whichever it is, so the key
  outlives the version that first stored it. `stats`, `get_usage` and
  `garbage_collect` count each key's bytes once. A match is checked, not trusted: the
  store hashes the version's own bytes and the holder's before sharing, so a holder
  whose bytes are gone or changed, or a version whose bytes differ from the
  `content_sha256` its finalize was given, keeps its own copy (a version with nothing
  equal is hashed no more than before). `import_artifact` hashes the bytes it writes
  and refuses ones that differ from the record's. Stored again, not shared:
  an import's bytes, a minted id's, another tenant's, a version with no digest, bytes
  under a build attempt's key (its signed upload URL may write it until its window
  closes, which the store cannot see), the copy a pointer gets when its canonical is
  deleted, and, on Postgres, a version whose holder another writer has locked at that
  moment: sharing never makes a writer wait.
- **Ids** may not contain `/`, `\` or `@v=`, be `..`, or end in `~` and 16 to 64
  lowercase hex digits (the blob key of another id's build attempt): `create_artifact`
  raises `ValueError`. Prefix filters (`list_versions_by_id_prefix`, `exclude_id_prefix`,
  `name_prefix`) compare exactly, case included; an empty `exclude_id_prefix` excludes
  nothing, and an empty prefix to `list_*_by_id_prefix` raises. An id you make up per
  computation (a `uuid4`) should be created with `minted=True`, so retention may
  collect its current value.

`schema_json`, `row_count` and `byte_size` describe the bytes. vestigo stores them and
does not parse the bytes. `register_validator(content_type, validate)` teaches
`verify_artifacts` to check one format. Without a validator, a blob is checked against
its digest only. One read can check its own bytes: `read_blob(id, version, verify=True)`
hashes them and raises `BlobNotVerified` unless they match the version's recorded
`content_sha256`, or when it records none (a row from before the column) or is neither
`ready` nor `superseded`. Missing bytes, and a version with no row, read as `None`, as
they do unverified.

## Names, aliases and tags

```python
store.set_name("word-counts", "counts", 3)  # one pointer per name, moved at will
store.resolve_name("word-counts")  # -> the ArtifactVersion
store.set_alias("model", "champion", "train", 7)
store.set_tag("train", 7, "dataset", "2026-10")
```

A protected alias changes only by approval: `request_alias_change`, then
`approve_alias_change` or `reject_alias_change`. With
`require_distinct_approver=True`, the requester cannot approve their own change. Pass
the change you reviewed, as `list_pending_changes` listed it, as `reviewed=`: a request
that replaced it since is refused rather than applied or discarded unseen. Every change
goes to the audit log (`read_audit`).

## Lineage

`input_versions` records which versions a version was computed from, as
`{artifact_uri(id, n): "id@v=n"}`. `find_dependents(id, n)` answers what read a
version, and `ancestor_transform_specs(version, max_depth=)` how it was made.

For structure richer than inputs, the graph holds content-addressed nodes. A version
records the node that produced it:

```python
from vestigo.graph import Edge, NodeSpec

model = NodeSpec("demo/model", b'{"layers": 2}')
program = NodeSpec("demo/program", b'{"lr": 0.1}', edges=(Edge("impl", 0, 0),))
version = store.create_artifact("weights", key, spec, definition=[model, program])

node = store.definition_of("weights", version)  # the program's id
store.graph.ancestors([node])  # [the model's id]
```

A node's id hashes its domain, its payload and its edges. vestigo never parses a
payload. An edge names a stored node's id, or the index of an earlier node in the same
batch, as `0` does above. `ancestors`, `dependents` and `topological_order` take a
`Traversal(max_depth=, max_nodes=)`. `max_depth` bounds the walk. `max_nodes` caps the
answer, not the walk: a walk that reaches more nodes raises `ValueError` after running
to its depth.

## Builds and attempts

A build is one run of a computation, found again by its `computation_key`:

```python
build_id = uuid.uuid4().hex
target_version = store.create_artifact(
    target, run_output_key(key, build_id, "model"), spec, minted=True, computation_key=key
)
builds.create_build(
    build_id,
    target,
    target_version,
    executor_ref="train@v1",
    computation_key=key,
    dispatch="external",
)
builds.open_attempt(
    build_id,
    "worker-1",
    writable_until=builds.now() + 3600,
    lease_owner="worker-1",
    lease_duration_seconds=60,
)
```

The build's target is the row its final release makes current. `dispatch="external"`
says the caller runs the work itself. The default, `runner`, lists the build for a
runner that claims it (`list_runnable_builds`, `claim_build`).

`find_open_build` and then `create_build` leave a gap: two processes can both find
nothing open and each open a build of one computation. To keep one execution per
computation, `builds.open_build` creates an external build and opens its first attempt
in one transaction, locked on the computation:

```python
build = builds.open_build(
    build_id,
    target,
    target_version,
    "worker-1",
    computation_key=key,
    executor_ref="train@v1",
    writable_until=builds.now() + 3600,
    lease_owner="worker-1",
)
if build.build_id != build_id:
    store.fail_artifact(target, target_version)  # this call's target, now unused
    ...  # another process's build is open: resume it, or refuse while its lease is live
```

It returns the computation's open build at that `occurrence` for that `tenant_id`. That
is the new build when this call opened it. Otherwise it is the build that was already
open, whose lease may have lapsed, and nothing is written. A caller that retries after
a call whose reply it lost passes the same build id and attempt: the build is its own
when both come back. With `beside=True` it opens the new build whatever else of the
computation is open, still in one transaction, so an open that fails leaves no pending
build behind. It looks nothing up, so there a retry with the same build id raises the
dialect's integrity error; `builds.get_build(build_id)` says whether the first call
committed.

An attempt holds the build under a lease, which the worker renews with
`builds.renew_lease(build_id, lease_owner)` well inside its duration; passing the
optional `attempt=attempt` keeps a fenced attempt's heartbeat from renewing a successor
that shares its owner. A renewal takes
the build's write lock and reads the clock once it holds it, as an acceptance does, so
time spent waiting for the lock counts against the lease. Every lease and write-window
decision reads `builds.now()`: the database server's clock on Postgres, so hosts whose
clocks disagree still agree on when a lease lapses (SQLite's is the one host's). Take
`writable_until` from it too, as above: a deadline from a host's own clock is off by that
host's skew. Housekeeping still reads each host's clock and is off by the same skew:
`cleanup_failed(max_age_seconds=)` and `sweep_zombie_builds`'s age cutoff,
`garbage_collect`'s idle floor (`min_idle_seconds`, against a last use an acceptance
records by the database's clock and other writes by the host's), `settled_attempts`
(a signed URL's expiry is the signing host's), and the day staged import bytes wait. Keep hosts within seconds of each other and those bounds are seconds off; a lease
is never decided by them. A lease that lapses stays lapsed: `renew_lease` returns False, the attempt cannot be opened again,
and its releases are rejected, so the build goes on only in a new attempt (a resume)
or a reclaim. An attempt a resume or a reclaim took the build from cannot be opened
again either, even once its successor's lease lapses. `builds.lapse_lease(build_id,
lease_owner)` ends a lease at once, under the build's write lock, so an acceptance
already under way commits before it and nothing of the attempt after it; it clears the
owner, so a renewal racing it from another thread cannot revive it, and fences the
attempt, so a host clock stepped back cannot either; `attempt=`, as for a
renewal, and on `builds.complete_build`, keeps a fenced attempt from ending its
successor's lease or completing its build, and `complete_build` with it refuses an
attempt whose lease has lapsed. `writable_until` bounds the attempt's whole write window. `builds.find_open_build(key)` finds the
build again after a crash.

## Releases

A release makes a set of outputs current together. A build has any number of
`checkpoint` releases and one `final`:

```python
release = releases.prepare(build_id, "worker-1", "checkpoint")
version = store.create_artifact(
    output_id,
    checkpoint_output_key(key, build_id, release.sequence, "state"),
    spec,
    minted=True,
    computation_key=key,
    release_id=release.release_id,
)
store.write_blob(output_id, version, data)
releases.accept(
    release.release_id, [StagedVersion(output_id, version, "{}", None, len(data), sha256)]
)
```

`accept` checks that the attempt still holds the lease, that every staged output's
bytes are stored at their declared size, and that no earlier release of the same kind
is still unsettled, and that no output's id already has a newer ready version, which
another writer committed meanwhile: accepting then would leave that id at the newer
value beside the rest of the release, so the release is rejected with
`ReleaseOvertaken` instead. Then it makes every output `ready` in one transaction. A
release that cannot be accepted is `abandon`ed, and its outputs never become current.

An output can also be an earlier version made current again, as a revert to an
earlier input does: `store.stage_promotion(output_id, old_version,
release_id=final.release_id)`, under an unsettled `final` release, copies it as a
`building` row and returns its `StagedVersion`, or `None`, writing nothing, when the
old version or its bytes are gone or it is no result (`building` or `failed`).
Accepted with the rest, the copies become current together; `promote_version` makes
one current on its own.

A checkpoint output gets its own key (`checkpoint_output_key`), so it is never the
cache hit for the computation itself. The final release attaches the build's target
row (`attach`) and completes the build. A final with no outputs ends the build without
a product.

**Resume.** `releases.resume(build_id, "worker-2", writable_until=..., from_release=...)`
opens a new attempt once the old lease has lapsed. The build keeps its identity and
its accepted releases. Every earlier attempt is fenced: its next `prepare`, `accept` or
`apply` raises `ReleaseRejected`. Whatever it left unsettled is abandoned.
`latest_accepted(build_id)` and `bundle(release_id)` give the new worker the state to
start from.

**Operations.** `accept` and `apply` run typed operations in the same transaction:

| Operation | Does |
| --- | --- |
| `AdvanceReference(name, release_id)` | points a head at an accepted release, which it then retains |
| `AssertReferenceRevision(name, revision)` | fails unless the head is at that revision (0: absent), guarding an advance after it |
| `AssignAuthority(target, release_id)` | makes an accepted release the single winner of an output slot |
| `CheckBuildLease(build_id, attempt)` | fails unless that attempt holds that build |
| `InsertAuditEvent(event)` | writes an audit row with the release |

`releases.reference(name)` returns `(release_id, revision)`, and the revision rises by
one on each move. A writer that read revision `r` moves the head with
`AssertReferenceRevision(name, r)`, so a concurrent move makes its update fail with
`OperationFailed` instead of overwriting.

## Retention

Nothing is deleted until you collect:

```python
store.retain("train", 7, kind="pin", holder="paper-figure-3")  # a root
store.garbage_collect(keep_superseded=2, max_idle_days=30, min_idle_seconds=600)
```

`garbage_collect` keeps every named, aliased or published version, the target of a
pending alias change, every version reachable from a root, and each id's current
value (except a minted id's). It also keeps whatever a kept version requires, and
anything used within `min_idle_seconds`. Of the rest, it collects what the policies
you pass select:

- `max_idle_days`: versions idle that long;
- `max_bytes`: the least recently used, down to 80% of the cap. Versions reading one
  blob key go together or not at all, at their newest one's use, since only together do
  they free its bytes;
- `keep_superseded`: each id's versions past that many earlier ones;
- `collectable`: versions you know nothing needs, such as
  `releases.collectable_checkpoints(keep=k)`: every accepted checkpoint except, of
  each unfinished build, its newest `k` and the one its attempt resumed from. A head's
  release survives anyway, since a head is a root.

With no policy set, nothing is collected. `dry_run=True` lists what a pass would
take. `release(...)` drops a root. A version that needs others beside its inputs
(the files of a folder, a manifest's parts) declares them with `requires=` on
`create_artifact`, and a kept version keeps them.

## Guards on Postgres

The store never rewrites a finished version, and its deletes spare what a root holds.
On Postgres, `store.install_guards()` makes the database refuse those for anyone, plain
SQL included: changing anything a `ready` or `superseded` version recorded (its id,
version, tenant, provenance hash, transform spec, principal, schema, row count, size,
creation time, digest, lineage, definition, release and computation key) or the bytes
it reads, moving it back to `building` or `failed`, or making a pointer current;
deleting a version a retention root holds (release the root first); and `TRUNCATE` on
any ledger table. What the store itself does still passes: a digest, lineage or
definition still empty on an older row may be filled in, as `content_digest`, an import
and `set_definitions` do; its last use moves, and it moves between `ready` and
`superseded`; it may come to read equal bytes another version stores; and a pointer
whose canonical is deleted gets its own copy. A refusal raises SQLSTATE `09000`
(`psycopg.errors.TriggeredActionException`).

A version another one requires is not held by that alone: `delete_artifact` may take it
(an explicit delete beats requirements), so the guard does too. Pin it to keep it.

Install them as a role that owns the tables, after the stores you use (builds,
releases, the graph) have made theirs: only tables that exist are guarded against
`TRUNCATE`. Making a trigger locks its table, so install while no writer runs. Install
again after an upgrade, since a migration that rebuilds a table drops its triggers; an
install that finds every trigger in place only replaces the functions, which waits for
no writer. A migration that rewrites what a finished version recorded would be refused
too; its release notes say to drop the triggers first. The owner can still drop them:
the guard binds an application role that does not own the tables.

## Where to go next

- The module list and every export: the [API reference](api.md).
- The lifecycles' TLA+ models: [`formal/`](../formal/README.md).
- PyTorch: [`docs/torch.md`](torch.md).
