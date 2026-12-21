"""Offline S1 Drive export regressions; execute the notebook's own helper definitions."""
import ast
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import tempfile
import unittest
from unittest import mock

_NOTEBOOK = Path(os.environ.get("S1_NOTEBOOK", Path(__file__).resolve().parents[1] / "phase3_01_terminology_mapping.ipynb"))


def load_helpers():
    required = {
        "IntegrityError", "safe_relative_path", "_size", "_hash",
        "file_digest", "verify_file", "_s1_verify_export_bundle",
        "_s1_promote_export", "s1_persist_terminology_bundle",
    }
    ns = dict(Path=Path, PurePosixPath=PurePosixPath, hashlib=hashlib, os=os,
              re=re, shutil=shutil, tempfile=tempfile, json=json,
              _BLOCK_SIZE=1024, _SHA256=re.compile(r"[0-9a-f]{64}\Z"))
    found = set()
    for cell in json.loads(_NOTEBOOK.read_text(encoding="utf-8"))["cells"]:
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        # Find the helpers without running any of the notebook's top-level IO.
        if not any(("def " + name + "(") in source or ("class " + name + "(") in source for name in required):
            continue
        tree = ast.parse(source)
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in required:
                exec(compile(ast.Module(body=[node], type_ignores=[]), str(_NOTEBOOK), "exec"), ns)
                found.add(node.name)
    assert found == required, required - found
    return ns


class DriveExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ns = load_helpers()
        cls.error = cls.ns["IntegrityError"]

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.source = root / "ssd" / "terminology"
        self.source.mkdir(parents=True)
        (self.source / "nested").mkdir()
        (self.source / "bindings.json").write_bytes(b'["binding"]')
        (self.source / "nested" / "provenance.json").write_bytes(b'{"source":"S8"}')
        self.manifest = []
        for path in sorted(self.source.rglob("*")):
            if path.is_file():
                size, digest = self.ns["file_digest"](path)
                self.manifest.append(dict(relative_path=path.relative_to(self.source).as_posix(),
                                          bytes=size, sha256=digest))
        (self.source / "files_manifest.json").write_text(json.dumps(self.manifest), encoding="utf-8")
        self.destination = root / "drive" / "runs" / "t123" / "terminology"

    def persist(self):
        return self.ns["s1_persist_terminology_bundle"](self.source, self.destination, self.manifest)

    def partials(self):
        return list(self.destination.parent.glob(".terminology.partial-*"))

    def clone_source(self):
        shutil.copytree(self.source, self.destination)

    def test_publish_and_reuse_identical_bundle_without_copy(self):
        result = self.persist()
        self.assertEqual(result, self.destination)
        self.assertEqual(self.partials(), [])
        original_inode = (result / "bindings.json").stat().st_ino
        with mock.patch.object(shutil, "copytree", side_effect=AssertionError("reuse must not copy")):
            self.assertEqual(self.persist(), result)
        self.assertEqual((result / "bindings.json").stat().st_ino, original_inode)

    def test_interrupted_copy_leaves_no_final_and_retry_succeeds(self):
        def break_copy(src, stage, **kwargs):
            (stage / "bindings.json").write_bytes(b"partial")
            self.assertFalse(self.destination.exists())
            raise RuntimeError("injected copy interruption")

        with mock.patch.object(shutil, "copytree", side_effect=break_copy):
            with self.assertRaisesRegex(RuntimeError, "copy interruption"):
                self.persist()
        self.assertFalse(self.destination.exists())
        self.assertEqual(self.partials(), [])
        self.assertEqual(self.persist(), self.destination)

    def test_abandoned_stage_is_not_a_final_export_and_does_not_block_retry(self):
        stale = self.destination.parent / ".terminology.partial-abandoned"
        stale.mkdir(parents=True)
        (stale / "old-partial").write_bytes(b"unfinished")
        self.assertEqual(self.persist(), self.destination)
        self.assertEqual((stale / "old-partial").read_bytes(), b"unfinished")
        self.assertEqual(self.partials(), [stale])

    def test_stage_hash_mismatch_never_published(self):
        real_copy = shutil.copytree

        def corrupt_copy(src, stage, **kwargs):
            with mock.patch.object(shutil, "copytree", real_copy):
                real_copy(src, stage, **kwargs)
            (stage / "bindings.json").write_bytes(b"corrupt")

        with mock.patch.object(shutil, "copytree", side_effect=corrupt_copy):
            with self.assertRaises(self.error):
                self.persist()
        self.assertFalse(self.destination.exists())
        self.assertEqual(self.partials(), [])

    def test_invalid_existing_final_preserved(self):
        self.destination.mkdir(parents=True)
        partial = self.destination / "bindings.json"
        partial.write_bytes(b"legacy partial")
        with mock.patch.object(shutil, "copytree", side_effect=AssertionError("conflict must not copy")):
            with self.assertRaisesRegex(self.error, "It was preserved"):
                self.persist()
        self.assertEqual(partial.read_bytes(), b"legacy partial")
        self.assertEqual(list(self.destination.iterdir()), [partial])

    def test_extra_file_in_existing_final_is_rejected(self):
        self.clone_source()
        extra = self.destination / "unexpected.json"
        extra.write_bytes(b"unexpected")
        with self.assertRaisesRegex(self.error, "It was preserved"):
            self.persist()
        self.assertEqual(extra.read_bytes(), b"unexpected")

    def test_changed_existing_manifest_bytes_rejected(self):
        self.clone_source()
        path = self.destination / "files_manifest.json"
        path.write_text(json.dumps(self.manifest, indent=2), encoding="utf-8")
        before = path.read_bytes()
        with self.assertRaisesRegex(self.error, "It was preserved"):
            self.persist()
        self.assertEqual(path.read_bytes(), before)

    def test_atomic_rename_occurs_only_after_stage_is_complete_and_verified(self):
        real_promote = self.ns["_s1_promote_export"]

        def check_then_promote(stage, destination):
            self.assertFalse(destination.exists())
            for record in self.manifest:
                self.assertEqual(self.ns["file_digest"](stage / record["relative_path"]),
                                 (record["bytes"], record["sha256"]))
            real_promote(stage, destination)
            self.assertFalse(stage.exists())

        with mock.patch.dict(self.ns, {"_s1_promote_export": check_then_promote}):
            self.assertEqual(self.persist(), self.destination)
        self.assertEqual(self.partials(), [])

    def test_concurrent_identical_publisher_reused(self):
        real_promote = self.ns["_s1_promote_export"]

        def concurrent_publish(stage, destination):
            self.clone_source()
            self.assertTrue(destination.exists())
            real_promote(stage, destination)  # must fail without replacing the winner

        with mock.patch.dict(self.ns, {"_s1_promote_export": concurrent_publish}):
            self.assertEqual(self.persist(), self.destination)
        self.assertEqual(self.partials(), [])

    def test_concurrent_different_publisher_not_overwritten(self):
        real_promote = self.ns["_s1_promote_export"]

        def concurrent_publish(stage, destination):
            self.clone_source()
            (destination / "bindings.json").write_bytes(b"different")
            real_promote(stage, destination)

        with mock.patch.dict(self.ns, {"_s1_promote_export": concurrent_publish}):
            with self.assertRaisesRegex(self.error, "It was preserved"):
                self.persist()
        self.assertEqual((self.destination / "bindings.json").read_bytes(), b"different")
        self.assertEqual(self.partials(), [])

    def test_same_root_still_verifies_hashes(self):
        self.destination = self.source
        with mock.patch.object(shutil, "copytree", side_effect=AssertionError("same path must not copy")):
            self.assertEqual(self.persist(), self.source)
            (self.source / "bindings.json").write_bytes(b"corrupt")
            with self.assertRaises(self.error):
                self.persist()

    def test_source_symlink_rejected_without_publication(self):
        extra = self.source / "link"
        extra.symlink_to(self.source / "bindings.json")
        with self.assertRaisesRegex(self.error, "symlink"):
            self.persist()
        self.assertFalse(self.destination.exists())

    def test_duplicate_manifest_entry_rejected(self):
        self.manifest.append(self.manifest[0])
        (self.source / "files_manifest.json").write_text(json.dumps(self.manifest), encoding="utf-8")
        with self.assertRaisesRegex(self.error, "Duplicate"):
            self.persist()
        self.assertFalse(self.destination.exists())


if __name__ == "__main__":
    unittest.main()
