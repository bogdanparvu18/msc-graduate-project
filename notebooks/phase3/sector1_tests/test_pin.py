"""Offline regression checks for S1's run-scoped terminology registry revision.

The tested functions and source call sites are extracted from the actual notebook,
without executing its environment bootstrap, Drive mounts or live imports.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import tempfile
import unittest
from urllib.parse import quote, unquote, urlsplit

_NOTEBOOK = Path(os.environ.get(
    "S1_NOTEBOOK", Path(__file__).resolve().parents[1] / "phase3_01_terminology_mapping.ipynb"))
_A = "a" * 40
_B = "b" * 40
_REPOSITORY = "fixture/project"


def load_helpers():
    required = {
        "IntegrityError", "file_digest", "verify_file", "S8Store", "ColabS8Store",
        "_validate_terminology_github_reference", "TerminologyRegistrySnapshot",
        "resolve_terminology_registry_snapshot", "_rag_github_path",
        "_rag_github_local_path", "_rag_github_temporary", "load_github_verified_artifact",
        "load_github_rag_evidence", "load_github_gi_supplement", "load_github_cest_package",
    }
    ns = dict(__name__=__name__, dataclass=dataclass, tempfile=tempfile,
              Path=Path, PurePosixPath=PurePosixPath, re=re, json=json,
              os=os, hashlib=hashlib, quote=quote, DEFAULT_REPOSITORY=_REPOSITORY,
              _BLOCK_SIZE=1024, _COMMIT=re.compile(r"[0-9a-f]{40}\Z"))
    found = set()
    trees = []
    for cell in json.loads(_NOTEBOOK.read_text(encoding="utf-8"))["cells"]:
        if cell["cell_type"] != "code":
            continue
        tree = ast.parse("".join(cell["source"]))
        trees.append(tree)
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in required:
                exec(compile(ast.Module(body=[node], type_ignores=[]), str(_NOTEBOOK), "exec"), ns)
                found.add(node.name)
    assert found == required, required - found
    # This fixture isolates ref resolution, transport and the shared real cache
    # loader, not the artifact-specific clinical schema definitions.
    def artifact_validator(payload, manifest):
        info = manifest["artifact"]
        if len(payload) != info["bytes"] or hashlib.sha256(payload).hexdigest() != info["sha256"]:
            raise ValueError("Fixture artifact bytes differ from manifest")
        return json.loads(payload)
    for name in ("_rag_github_validate_manifest", "_gi_github_validate_manifest", "_cest_github_manifest"):
        ns[name] = json.loads
    for name in ("_rag_github_validate_bundle", "_gi_github_validate_package", "_cest_github_package"):
        ns[name] = artifact_validator
    return ns, trees


class MovingBranch:
    """A registry whose branch changes after the first commit API read."""
    def __init__(self, origin_ref="main", commit=_A):
        self.origin_ref = origin_ref
        self.head = commit
        self.urls = []
        self.wrong_artifact = False

    def __call__(self, url, destination):
        self.urls.append(url)
        path = urlsplit(url)
        if path.netloc == "api.github.com":
            self.assert_api_path(path.path)
            result = {"sha": self.head}
            self.head = _B
            destination.write_text(json.dumps(result), encoding="utf-8")
            return
        if path.netloc != "raw.githubusercontent.com":
            raise AssertionError(f"Unexpected remote host {path.netloc}")
        owner, repo, ref, source = path.path.lstrip("/").split("/", 3)
        if f"{owner}/{repo}" != _REPOSITORY:
            raise AssertionError("Wrong registry")
        origin_or_commit = unquote(ref)
        commit = self.head if origin_or_commit == self.origin_ref else origin_or_commit
        label = source.split(".")[0]
        artifact_data = json.dumps({"label": label, "commit": commit}).encode("utf-8")
        if source.endswith(".manifest.json"):
            data = json.dumps({"artifact": {"path": f"{label}.json", "bytes": len(artifact_data),
                                               "sha256": hashlib.sha256(artifact_data).hexdigest()}}).encode()
        elif source.endswith(".json"):
            data = b"invalid bytes" if self.wrong_artifact else artifact_data
        else:
            raise AssertionError(f"Unexpected source {source}")
        destination.write_bytes(data)

    def assert_api_path(self, path):
        if path != "/repos/" + _REPOSITORY + "/commits/" + quote(self.origin_ref, safe=""):
            raise AssertionError(f"Unexpected commit lookup {path}")


class TerminologyRegistryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ns, cls.trees = load_helpers()
        cls.error = cls.ns["IntegrityError"]

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.transport = MovingBranch()
        self.configs = [
            dict(repository=_REPOSITORY, ref="main", manifest_path=f"{label}.manifest.json")
            for label in ("rag", "gi", "cest")
        ]

    def snapshot(self, transport=None):
        return self.ns["resolve_terminology_registry_snapshot"](
            self.configs, self.root / "resolution", transport or self.transport)

    def load(self, snapshot, config, label):
        function = self.ns[{"rag": "load_github_rag_evidence", "gi": "load_github_gi_supplement",
                            "cest": "load_github_cest_package"}[label]]
        return function(**snapshot.source_kwargs(config), manifest_path=config["manifest_path"],
                        cache_root=self.root / "cache", fetch=self.transport, attempts=1)

    def test_advancing_main_never_changes_RAG_GI_CEST_revision(self):
        snapshot = self.snapshot()
        self.assertEqual(snapshot.record(), {
            "schema_version": "mmvqa-s1-terminology-registry-snapshot-v1",
            "repository": _REPOSITORY, "origin_ref": "main", "resolved_commit": _A})
        self.assertEqual(self.transport.head, _B)
        for config, label in zip(self.configs, ("rag", "gi", "cest")):
            document, provenance = self.load(snapshot, config, label)
            self.assertEqual(document, {"label": label, "commit": _A})
            self.assertEqual(provenance["repository_origin_ref"], "main")
            self.assertEqual(provenance["repository_ref"], _A)
            self.assertEqual(provenance["repository_resolved_commit"], _A)
            self.assertEqual(provenance["vm_sha256"], provenance["source_sha256"])
            snapshot.verify_source(config, provenance)
        raw_urls = [url for url in self.transport.urls if "raw.githubusercontent.com" in url]
        self.assertEqual(len(raw_urls), 9)  # two manifest reads plus artifact, times 3
        self.assertTrue(all(f"/{_A}/" in url for url in raw_urls))
        self.assertEqual(sum("api.github.com" in url for url in self.transport.urls), 1)

    def test_invalid_sha_response_and_explicit_sha_mismatch_fail_closed(self):
        for invalid_sha in ("main", "A" * 40, "a" * 39, None):
            with self.subTest(invalid_sha=invalid_sha):
                with self.assertRaises(self.error):
                    self.snapshot(MovingBranch(commit=invalid_sha))
        for config in self.configs:
            config["ref"] = _A
        with self.assertRaises(self.error):
            self.snapshot(MovingBranch(origin_ref=_A, commit=_B))
        self.assertEqual(list((self.root / "resolution").iterdir()), [])

    def test_incompatible_config_and_mutation_fail_closed(self):
        self.configs[1]["ref"] = "different-branch"
        with self.assertRaises(self.error):
            self.snapshot()
        self.assertEqual(self.transport.urls, [])
        self.configs[1]["ref"] = "main"
        self.configs[2]["repository"] = "another/project"
        with self.assertRaises(self.error):
            self.snapshot()
        self.assertEqual(self.transport.urls, [])
        self.configs[2]["repository"] = _REPOSITORY
        snapshot = self.snapshot()
        self.configs[2]["ref"] = _B
        with self.assertRaises(self.error):
            self.load(snapshot, self.configs[2], "cest")
        self.assertEqual(len(self.transport.urls), 1)

    def test_immutable_revision_does_not_replace_content_hash_check(self):
        snapshot = self.snapshot()
        self.transport.wrong_artifact = True
        with self.assertRaises(RuntimeError):
            self.load(snapshot, self.configs[0], "rag")
        self.transport.wrong_artifact = False
        _, provenance = self.load(snapshot, self.configs[0], "rag")
        self.assertEqual(provenance["cache_status"], "downloaded_and_verified")
        Path(provenance["local_path"]).write_text("tampered", encoding="utf-8")
        with self.assertRaises(self.error):
            snapshot.verify_source(self.configs[0], provenance)

    def test_cross_revision_provenance_never_exports(self):
        snapshot = self.snapshot()
        _, provenance = self.load(snapshot, self.configs[0], "rag")
        provenance["repository_resolved_commit"] = _B
        with self.assertRaises(self.error):
            snapshot.verify_source(self.configs[0], provenance)

    def test_all_notebook_runtime_ingestions_use_snapshot(self):
        """Verify call sites, not just the helper, enforce one pin."""
        calls = []
        for tree in self.trees:
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                    calls.append(node)
        self.assertEqual(sum(node.func.id == "resolve_terminology_registry_snapshot" for node in calls), 1)
        for label, config_name in (("rag_evidence", "RAG_GITHUB_CONFIG"),
                                   ("gi_supplement", "GI_GITHUB_CONFIG"),
                                   ("cest_package", "CEST_GITHUB_CONFIG")):
            matches = [node for node in calls if node.func.id == "load_github_" + label]
            self.assertEqual(len(matches), 1)
            keyword_expansions = [item.value for item in matches[0].keywords if item.arg is None]
            self.assertEqual(len(keyword_expansions), 1)
            self.assertEqual(ast.unparse(keyword_expansions[0]),
                             f"TERMINOLOGY_REGISTRY_SNAPSHOT.source_kwargs({config_name})")


if __name__ == "__main__":
    unittest.main()
