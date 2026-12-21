"""Offline S1 publication regression tests, exercising the notebook implementation."""
import ast
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import tempfile
from urllib.parse import parse_qs, quote, urlsplit
import unittest
from unittest.mock import patch

OLD = "20261220T000000_000001Z"
NEW = "20261221T000000_000002Z"
UNPUBLISHED_OLD = "20261219T000000_000000Z"
REPO = "owner/repo"
PREFIX = "outputs/phase3/sector1"
LATEST = PREFIX + "/latest.json"


def notebook_path():
    if os.environ.get("S1_NOTEBOOK"):
        return Path(os.environ["S1_NOTEBOOK"])
    relative = Path("notebooks/phase3/phase3_01_terminology_mapping.ipynb")
    for directory in Path(__file__).resolve().parents:
        if (directory / relative).is_file():
            return directory / relative
    raise RuntimeError("Set S1_NOTEBOOK to the notebook path")


class QuietProgress:
    def __init__(self, *args, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def update(self, *args):
        pass


def load_implementation():
    notebook = json.loads(notebook_path().read_text(encoding="utf-8"))
    wanted = {"_S1GitHubPublication", "sector1_repository_path", "publish_sector1_exports"}
    selected = []
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code" and "def publish_sector1_exports(" in "".join(cell["source"]):
            tree = ast.parse("".join(cell["source"]))
            selected = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))
                        and node.name in wanted]
    if {node.name for node in selected} != wanted:
        raise RuntimeError("Missing S1 publication implementation")
    namespace = dict(datetime=datetime, hashlib=hashlib, json=json, Path=Path, PurePosixPath=PurePosixPath,
                     re=re, quote=quote, tqdm=QuietProgress, ThreadPoolExecutor=ThreadPoolExecutor,
                     as_completed=as_completed, print=lambda *args: None)
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(notebook_path()), "exec"), namespace)
    return namespace


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def blob_oid(payload):
    return hashlib.sha1(b"blob " + str(len(payload)).encode() + b"\0" + payload).hexdigest()


class FakeGit:
    """Immutable Git snapshots + SHA-1 object store, with expected-parent pushes."""
    def __init__(self, history_method):
        self.history_method = history_method
        self.snapshots = {"0" * 40: {}}
        self.parents = {"0" * 40: None}
        self.tip = "0" * 40
        self.blobs = {}
        self.writes = []
        self.heads = 0
        self.before_head = None
        self.before_commit = None

    def __call__(self, *args):
        self.heads = 0
        return self

    def _append(self, changes, message, *, remove=()):
        previous = self.tip
        snapshot = self.snapshots[previous].copy()
        for name in remove:
            snapshot.pop(name)
        snapshot.update(changes)
        self.tip = f"{len(self.snapshots):040x}"
        self.parents[self.tip] = previous
        self.snapshots[self.tip] = snapshot
        self.writes.append((self.tip, message))
        return self.tip

    def head(self):
        self.heads += 1
        if self.before_head:
            self.before_head(self)
        return self.tip

    def read(self, path, commit, *, missing_ok=False):
        snapshot = self.snapshots[commit]
        if path in snapshot:
            return snapshot[path]
        if any(name.startswith(path + "/") for name in snapshot):
            return b"directory"
        if missing_ok:
            return None
        raise RuntimeError("Missing remote file: " + path)

    def api(self, method, target, body=None, **kwargs):
        query = parse_qs(urlsplit(target).query)
        assert method == "GET" and urlsplit(target).path == "/commits"
        assert query["per_page"] == ["2"]
        path, commit = query["path"][0], query["sha"][0]
        result = []
        while commit is not None and len(result) < 2:
            parent = self.parents[commit]
            before = self.snapshots[parent].get(path) if parent is not None else None
            if self.snapshots[commit].get(path) != before:
                result.append({"sha": commit})
            commit = parent
        return result

    def publication_origin(self, path, head):
        return self.history_method(self, path, head)

    def blob(self, payload):
        oid = blob_oid(payload)
        self.blobs[oid] = payload
        return oid

    def commit(self, entries, parent, message, *, relocate_from=None):
        if self.before_commit:
            self.before_commit(self, message)
        if self.tip != parent:
            raise RuntimeError("GitHub branch changed during publication")
        changes = {row["path"]: self.blobs[row["sha"]] for row in entries}
        remove = []
        if relocate_from is not None:
            legacy_root, expected = relocate_from
            assert all(blob_oid(self.snapshots[parent][legacy_root + "/" + name]) == oid
                       for name, oid in expected.items())
            remove = [legacy_root + "/" + name for name in expected]
        return self._append(changes, message, remove=remove)

    def close(self):
        pass


class PublicationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.namespace = load_implementation()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.fake = FakeGit(self.namespace["_S1GitHubPublication"].publication_origin)
        self.patcher = patch.dict(self.namespace, {"_S1GitHubPublication": self.fake})
        self.patcher.start()
        self.addCleanup(self.patcher.stop)
        self.configuration = {
            "repository": REPO, "branch": "main", "output_prefix": PREFIX, "workers": 1,
            "disable_progress": True, "max_file_bytes": 50 * 1024 * 1024,
            "extensions": {".json", ".py"}, "write_pause_seconds": 0,
        }

    def export(self, run):
        relative = Path("outputs/phase3/sector1/runs") / run / "terminology"
        vm, drive = self.root / "vm" / relative, self.root / "drive" / relative
        files = {
            "sector2_binding_contract.json": encoded({"schema_version": "mmvqa-sector2-binding-contract-v1",
                                                      "required_artifacts": ["facts.json"], "module": "binding.py"}),
            "facts.json": encoded({"run_id": run}),
            "binding.py": b"# binding code\n",
            # Contents are opaque to the publisher and must be exact on VM / Drive.
            "facts.parquet": b"PAR1 exact bytes PAR1",
        }
        inventory = [{"relative_path": name, "bytes": len(data), "sha256": digest(data)}
                     for name, data in sorted(files.items())]
        files["files_manifest.json"] = encoded(inventory)
        for directory in (vm, drive):
            directory.mkdir(parents=True, exist_ok=True)
            for name, data in files.items():
                (directory / name).write_bytes(data)
        return vm, drive

    def publish(self, run):
        vm, drive = self.export(run)
        return self.namespace["publish_sector1_exports"](
            vm, run, self.configuration, "test-credential", drive_root=drive)

    def latest(self):
        return json.loads(self.fake.read(LATEST, self.fake.tip))

    def test_old_new_retry_old_is_read_only_and_preserves_origin(self):
        old = self.publish(OLD)
        new = self.publish(NEW)
        current_latest = self.fake.read(LATEST, self.fake.tip)
        self.fake._append({"unrelated.txt": b"unrelated"}, "Unrelated change")
        writes = list(self.fake.writes)
        again = self.publish(OLD)
        self.assertEqual(again["data_commit"], old["data_commit"])
        self.assertEqual(again["publication_status"], "historical_verified")
        self.assertEqual(again["active_latest_run_id"], NEW)
        self.assertIsNone(again["pointer_commit"])
        self.assertNotEqual(old["data_commit"], new["data_commit"])
        self.assertEqual(self.fake.writes, writes)
        self.assertEqual(self.fake.read(LATEST, self.fake.tip), current_latest)
        self.assertEqual(self.latest()["run_id"], NEW)

    def test_same_run_retry_no_write_and_pinned_data_commit(self):
        first = self.publish(OLD)
        self.fake._append({"unrelated.txt": b"unrelated"}, "Unrelated change")
        writes = list(self.fake.writes)
        again = self.publish(OLD)
        self.assertEqual(again["data_commit"], first["data_commit"])
        self.assertEqual(self.fake.writes, writes)
        self.assertEqual(self.latest()["data_commit"], first["data_commit"])

    def test_unpublished_historical_export_is_refused_without_write(self):
        self.publish(NEW)
        writes = list(self.fake.writes)
        with self.assertRaisesRegex(ValueError, "Historical export is not published"):
            self.publish(UNPUBLISHED_OLD)
        self.assertEqual(self.fake.writes, writes)
        self.assertEqual(self.latest()["run_id"], NEW)

    def test_retry_after_data_commit_before_pointer_preserves_origin(self):
        self.publish(OLD)
        def fail_promotion(fake, message):
            if message.startswith("Promote"):
                raise RuntimeError("simulated interrupted pointer commit")
        self.fake.before_commit = fail_promotion
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            self.publish(NEW)
        self.fake.before_commit = None
        origin = self.fake.tip
        self.fake._append({"unrelated.txt": b"unrelated"}, "Unrelated change")
        result = self.publish(NEW)
        self.assertEqual(result["data_commit"], origin)
        self.assertEqual(self.latest()["data_commit"], origin)

    def test_existing_run_id_recovers_origin_even_if_pointer_pin_was_wrong(self):
        first = self.publish(OLD)
        wrong_pin = self.fake.tip
        self.assertNotEqual(first["data_commit"], wrong_pin)
        pointer = self.latest()
        pointer["data_commit"] = wrong_pin
        self.fake._append({LATEST: encoded(pointer)}, "Old buggy pointer")
        result = self.publish(OLD)
        self.assertEqual(result["data_commit"], first["data_commit"])
        self.assertEqual(self.latest()["data_commit"], first["data_commit"])

    def test_concurrent_pointer_change_refuses_promotion(self):
        first = self.publish(OLD)
        competing = self.latest()
        competing["run_id"] = "20261222T000000_000000Z"
        def move_latest(fake):
            if fake.heads == 2:
                fake._append({LATEST: encoded(competing)}, "Concurrent publication")
        self.fake.before_head = move_latest
        with self.assertRaisesRegex(RuntimeError, "Another publication updated"):
            self.publish(NEW)
        self.assertEqual(self.latest()["run_id"], competing["run_id"])
        self.assertEqual(self.latest()["data_commit"], first["data_commit"])

    def test_concurrent_change_after_cas_cannot_be_overwritten(self):
        self.publish(OLD)
        def competing_commit(fake, message):
            if message.startswith("Promote"):
                fake._append({"other.txt": b"race"}, "Concurrent branch commit")
        self.fake.before_commit = competing_commit
        with self.assertRaisesRegex(RuntimeError, "branch changed"):
            self.publish(NEW)
        self.assertEqual(self.latest()["run_id"], OLD)

    def test_historical_files_mutated_at_head_are_not_reported_verified(self):
        old = self.publish(OLD)
        self.publish(NEW)
        self.fake._append({old["root"] + "/facts.json": b"bad bytes"}, "Unexpected mutation")
        writes = list(self.fake.writes)
        with self.assertRaisesRegex(ValueError, "GitHub SHA-256 verification failed"):
            self.publish(OLD)
        self.assertEqual(self.fake.writes, writes)
        self.assertEqual(self.latest()["run_id"], NEW)

    def test_ambiguous_commit_history_is_rejected_even_if_latest_bytes_identical(self):
        first = self.publish(OLD)
        path = first["publication_manifest_path"]
        original = self.fake.read(path, self.fake.tip)
        self.fake._append({path: b"different"}, "Unexpected manifest update")
        self.fake._append({path: original}, "Unexpected manifest restoration")
        writes = list(self.fake.writes)
        with self.assertRaisesRegex(ValueError, "immutable publication commit"):
            self.publish(OLD)
        self.assertEqual(self.fake.writes, writes)

    def test_invalid_latest_chronology_fails_closed(self):
        self.publish(OLD)
        pointer = self.latest()
        pointer["run_id"] = "20261321T000000_000001Z"
        self.fake._append({LATEST: encoded(pointer)}, "Invalid pointer date")
        writes = list(self.fake.writes)
        with self.assertRaisesRegex(ValueError, "Invalid chronological"):
            self.publish(NEW)
        self.assertEqual(self.fake.writes, writes)


if __name__ == "__main__":
    unittest.main()
