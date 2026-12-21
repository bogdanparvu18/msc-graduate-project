"""Offline tests of S1's actual notebook mapping functions.

Run with unittest discovery. Set S1_NOTEBOOK to use a notebook outside the
repository. S1_PUBLISHED_TERMINOLOGY optionally points to historical export
metadata for the version-bound regression checks.
"""
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import re
import unittest
import unicodedata
from collections import Counter, defaultdict
from datetime import date
from urllib.parse import urlparse

import pandas as pd


NOTEBOOK = Path(os.environ.get(
    "S1_NOTEBOOK",
    Path(__file__).resolve().parents[1] / "phase3_01_terminology_mapping.ipynb",
))

FUNCTIONS = {
    "canonical_json", "canonical_sha256", "parse_attribute_constraints",
    "canonical_attribute_constraints", "mst_lookup_key", "terminology_key",
    "terminology_json", "terminology_candidate", "cest_pinned_candidates",
    "cest_constraints_attested", "validate_cest_applied_review",
    "cest_decision_facts", "propose_mapping_candidates", "apply_mapping_decisions",
    "_terminology_finalize_crosswalk", "snomed_description_policy", "rag_json",
    "rag_text", "rag_lexical_key", "rag_records", "rag_constraints",
    "rag_validate_bundle", "rag_evidence", "rag_snomed_concept_rule",
    "rag_decision_context", "_rag_legacy_snomed_decision",
    "rag_validate_decision_pipeline", "rag_apply_decision_pipeline",
    "build_rag_mapping_reviews", "validate_snomed_mapping_policy_application",
    "_cb_constraints", "_sc_constraints",
}
CONSTANTS = {
    "TERMINOLOGY_CROSSWALK_COLUMNS", "CEST_REVIEW_VALIDATORS", "CEST_DECISION_RULES",
    "RAG_REVIEWER", "RAG_LEXICAL_TERMINOLOGIES", "RAG_RELATIONS",
    "SNOMED_CONCEPT_POLICY_VERSION", "RAG_SNOMED_POLICY_REQUIREMENTS",
    "RAG_AUDIT_COLUMNS", "RAG_DECISION_FACT_FIELDS", "RAG_DECISION_VALUE_FIELDS",
    "RAG_DECISION_MATCH_METHODS", "RAG_DECISION_ACTIONS",
    "RAG_DECISION_PIPELINE", "_cest_insert_at",
}


def load_live_functions():
    """Load definitions without executing any notebook acquisition/export cells."""
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    namespace = {
        "copy": copy, "hashlib": hashlib, "json": json, "re": re,
        "unicodedata": unicodedata, "Counter": Counter, "defaultdict": defaultdict,
        "date": date, "urlparse": urlparse, "pd": pd,
    }
    policy_invocation = None
    for index, cell in enumerate(cells):
        if cell["cell_type"] != "code":
            continue
        tree = ast.parse("".join(cell["source"]))
        if any(isinstance(node, ast.FunctionDef) and
               node.name == "validate_snomed_mapping_policy_application" for node in tree.body):
            policy_invocation = [node for node in tree.body if not isinstance(node, ast.FunctionDef)]
        for node in tree.body:
            wanted = isinstance(node, ast.FunctionDef) and node.name in FUNCTIONS
            if isinstance(node, ast.Assign):
                wanted = any(isinstance(target, ast.Name) and target.id in CONSTANTS
                             for target in node.targets)
                # Keep the actual CEST insertion into the ordered decision pipeline.
                wanted = wanted or ast.unparse(node).startswith(
                    "RAG_DECISION_PIPELINE[_cest_insert_at:_cest_insert_at] =")
            if wanted:
                exec(compile(ast.Module([node], type_ignores=[]),
                             f"{NOTEBOOK}:cell{index}", "exec"), namespace)
    return namespace, policy_invocation


def term(terminology="MST"):
    return {"terminology": terminology, "term_id": "fixture:target",
            "term_type": "finding", "preferred_term": "Fixture target",
            "source_sha256": "a" * 64, "source_locator": "Sheet!R4",
            "source_url": "https://example.invalid/source", "section": "Enteroscopy"}


def profile(label, kind="disorder"):
    return {"class_label": label, "outcome": "mapped", "rationale": "Synthetic fixture",
            "passage_ids": ["dataset", "independent"],
            "snomed_concept_policy": {"policy_version": "snomed-concept-policy-v1",
                                     "search_aliases": [label],
                                     "rules": [{"rule_id": label + ":rule", "semantic_tags": [kind],
                                                "accepted_fsn_labels": [label], "match_labels": [label],
                                                "passage_ids": ["independent"], "relation": "exact",
                                                "rationale": "Synthetic fixture"}]}}


def evidence(profiles, decisions=()):
    return {"schema_version": "mmvqa-rag-evidence-v1",
            "policy_version": "concept-bound-mapping-v2", "review_date": "2026-11-16",
            "sources": [{"source_id": label, "title": label,
                         "url": "https://example.invalid/" + label,
                         "independent_of_dataset": label == "independent",
                         "source_role": "dataset_definition" if label == "dataset" else "independent"}
                        for label in ("dataset", "independent")],
            "passages": [{"passage_id": label, "source_id": label,
                          "location": "fixture", "paraphrase": "Synthetic fixture only"}
                         for label in ("dataset", "independent")],
            "profiles": profiles, "target_decisions": list(decisions)}


def source_attested_mst():
    entry = term()
    constraints = [
        {"attribute": "Type", "value": "Fixture subtype", "source_locator": "Sheet!R4C3"},
        {"attribute": "Location", "value": "Fixture location", "source_locator": "Sheet!R4C4"},
    ]
    class_row = {"dataset_class_id": "fixture:class", "normalized_label": "fixture finding"}
    proposal = {"class_label": class_row["normalized_label"], "target_id": entry["term_id"],
                "relation": "compositional", "source_sha256": entry["source_sha256"],
                "required_attribute_constraints": constraints, "justification": "Synthetic fixture"}
    decision = {**proposal, "terminology": "MST", "target_term": entry["preferred_term"],
                "target_type": entry["term_type"], "decision": "approved", "rationale": "Fixture",
                # Intentional permutation between a source-located candidate and its review.
                "required_attribute_constraints": list(reversed(constraints))}
    bundles = {"MST": {"manifest": {"sha256": entry["source_sha256"]},
                       "terms": pd.DataFrame([entry]),
                       "attributes": pd.DataFrame([{"term_id": entry["term_id"], **item}
                                                   for item in constraints]),
                       "synonyms": pd.DataFrame(columns=["term_id", "synonym"])}}
    return class_row, entry, constraints, proposal, decision, bundles


class MappingRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ns, cls.invocation = load_live_functions()

    def test_canonical_expression_keeps_provenance_and_legacy_parser_order(self):
        _, _, constraints, _, _, _ = source_attested_mst()
        parse, canon = self.ns["parse_attribute_constraints"], self.ns["canonical_attribute_constraints"]
        self.assertEqual(parse(constraints), constraints)
        self.assertEqual(canon(constraints), canon(list(reversed(constraints))))
        self.assertEqual(set(map(self.ns["canonical_json"], canon(constraints))),
                         set(map(self.ns["canonical_json"], constraints)))
        canonical = canon(constraints)
        canonical[0]["source_locator"] = "changed"
        self.assertEqual(constraints[1]["source_locator"], "Sheet!R4C4")
        self.assertEqual(canon({"Type": "A", "Location": "B"}), canon({"Location": "B", "Type": "A"}))
        for consumer in ("rag_constraints", "_cb_constraints", "_sc_constraints"):
            self.assertEqual(self.ns[consumer](constraints), canon(constraints))

    def test_propose_rag_review_and_apply_share_the_same_mapping_identity(self):
        cls, entry, constraints, proposal, decision, bundles = source_attested_mst()
        policy = evidence([profile(cls["normalized_label"])], [decision])
        proposals = {"rows": [proposal, {**proposal, "required_attribute_constraints": constraints[::-1]}]}
        prepared = self.ns["propose_mapping_candidates"](
            pd.DataFrame([cls]), bundles, proposals, evidence_bundle=policy)
        candidate = prepared["crosswalk"].loc[lambda rows: rows["terminology"].eq("MST")]
        self.assertEqual(len(candidate), 1)
        candidate_id = candidate.iloc[0]["mapping_id"]
        self.assertEqual(candidate.iloc[0]["mapping_status"], "candidate_review_required")
        review = self.ns["build_rag_mapping_reviews"](prepared, policy)
        self.assertEqual(len(review["reviews"]["reviews"]), 1)
        approved = self.ns["apply_mapping_decisions"](prepared, review["reviews"])["crosswalk"]
        mapped = approved.loc[approved["terminology"].eq("MST")]
        self.assertEqual(len(mapped), 1)
        self.assertEqual(mapped.iloc[0]["mapping_id"], candidate_id)
        self.assertEqual(mapped.iloc[0]["mapping_status"], "approved")
        audit = review["audit"].loc[review["audit"]["terminology"].eq("MST")]
        self.assertEqual(audit.iloc[0]["mapping_id"], candidate_id)
        self.assertEqual(audit.iloc[0]["verdict"], "accepted")
        self.assertEqual(self.ns["canonical_attribute_constraints"](constraints),
                         json.loads(mapped.iloc[0]["required_attribute_constraints_json"]))
        # External review API must use the same key for out-of-order records.
        alternate = copy.deepcopy(review["reviews"])
        alternate["reviews"][0]["required_attribute_constraints"].reverse()
        result = self.ns["apply_mapping_decisions"](prepared, alternate)["crosswalk"]
        self.assertEqual(result.loc[result["terminology"].eq("MST"), "mapping_id"].tolist(), [candidate_id])
        duplicate = copy.deepcopy(review["reviews"])
        duplicate["reviews"].extend(alternate["reviews"])
        with self.assertRaisesRegex(ValueError, "Duplicate review decision"):
            self.ns["apply_mapping_decisions"](prepared, duplicate)

    def test_version_bound_published_mapping_ids(self):
        """2026-11-16.cest1 published IDs, raw fields from the saved S1 crosswalk."""
        rows = [
            ("map:111733714f308047e32f57b4", "kvasir_capsule:c3bc395e22186451236f6b73", "MST",
             "MST3:Luminal_findings:R34:C2", "f4cf8e2fb50b74d9910295974b96f34c5bcb2813a8eb55796fb9e4ced5b98564",
             [{"attribute": "Type", "source_locator": "Luminal_findings!R34C3:C4", "value": "Fresh"}]),
            ("map:da01aafaf19cf14f3b7c859b", "kvasir_capsule:cd8df86d4f104b3143cc4f78", "MST",
             "MST3:Luminal_findings:R34:C2", "f4cf8e2fb50b74d9910295974b96f34c5bcb2813a8eb55796fb9e4ced5b98564",
             [{"attribute": "Type", "source_locator": "Luminal_findings!R36C4", "value": "Hematin"}]),
            ("map:9419ca89f4c723cb6e9bcb56", "kvasir_capsule:cd8df86d4f104b3143cc4f78", "CEST",
             "CEST2005:T06:blood", "c4f3c4562e4e999bb35b176471a2cbbb33f35d872cbeb55adc060b6e26650874",
             [{"attribute": "Type", "value": "Hematin"}]),
            ("map:bb5b7dcd5b3939e7d0306a14", "kvasir_capsule:f5398876eb2cebb8704ca29b", "SNOMED_CT",
             "429040005", "123a8b54fb3bb27e46e2a16d8b23af3538b4e3290f9823f01e3494565bc3e4d9", []),
            ("map:c49650a2f632a2bfda8723f5", "kvasir_capsule:f5398876eb2cebb8704ca29b", "SNOMED_CT",
             "56208002", "123a8b54fb3bb27e46e2a16d8b23af3538b4e3290f9823f01e3494565bc3e4d9", []),
        ]
        for expected, cid, terminology, target_id, source_sha, constraints in rows:
            with self.subTest(mapping_id=expected):
                candidate = self.ns["terminology_candidate"](
                    {"dataset_class_id": cid, "normalized_label": "fixture"},
                    {**term(terminology), "term_id": target_id, "source_sha256": source_sha},
                    constraints=constraints)
                self.assertEqual(candidate["mapping_id"], expected)

    def test_cest_review_permutation_is_valid_but_changed_provenance_is_not(self):
        cls, entry, constraints, _, _, _ = source_attested_mst()
        entry["terminology"] = "CEST"
        decision = {"class_label": cls["normalized_label"], "target_id": entry["term_id"],
                    "source_sha256": entry["source_sha256"], "target_term": entry["preferred_term"],
                    "target_type": entry["term_type"], "source_locator": entry["source_locator"],
                    "relation": "compositional", "decision": "approved",
                    "required_attribute_constraints": constraints}
        context = {"cest_pinned_decisions": [decision],
                   "bundles": {"CEST": {"manifest": {"source_fingerprint": entry["source_sha256"]},
                                       "attributes": pd.DataFrame([
                                           {"term_id": entry["term_id"], "source_sha256": entry["source_sha256"],
                                            "value_kind": "enumerated", **item} for item in constraints])}}}
        review = {**decision, "required_attribute_constraints": copy.deepcopy(constraints[::-1])}
        self.ns["validate_cest_applied_review"](review, context, entry)
        review["required_attribute_constraints"][0]["source_locator"] = "other"
        with self.assertRaisesRegex(ValueError, "differs from its source-pinned policy"):
            self.ns["validate_cest_applied_review"](review, context, entry)

    def test_runtime_validates_non_ulcer_approvals_and_fails_closed(self):
        # This is the actual notebook validation call, not merely a direct call
        # to the old generic helper (which already worked for non-ulcer rows).
        bundle = evidence([profile("ulcer"), profile("fixture finding", "finding")])
        digest = self.ns["canonical_sha256"](bundle)
        mappings, audits = [], []
        for number, (label, kind) in enumerate((("ulcer", "disorder"), ("fixture finding", "finding"))):
            row = {"mapping_id": f"map:{number}", "dataset_class_id": f"class:{number}",
                   "terminology": "SNOMED_CT", "normalized_label": label,
                   "target_id": f"fixture:{number}", "target_term": label, "target_type": kind,
                   "source_sha256": "b" * 64, "mapping_status": "approved",
                   "relation": "exact", "required_attribute_constraints_json": "[]"}
            mappings.append(row)
            audits.append({**row, "verdict": "accepted", "bundle_sha256": digest,
                           "concept_policy_rule_id": label + ":rule"})
        env = dict(self.ns, CROSSWALK=pd.DataFrame(mappings), RAG_MAPPING_AUDIT=pd.DataFrame(audits),
                   RAG_RUNTIME_EVIDENCE_PACKAGE=bundle, RAG_SOURCE_PROVENANCE={},
                   RUN_ID="fixture", RUN_DIR=None, RAG_GITHUB_CONFIG={},
                   verify_rag_run=lambda *args, **kw: None, display=lambda *args: None)
        runtime = compile(ast.Module(self.invocation, type_ignores=[]), str(NOTEBOOK), "exec")
        exec(runtime, env)
        self.assertEqual(env["SNOMED_POLICY_APPLICATION"]["approved_mappings_checked"], 2)
        env["RAG_MAPPING_AUDIT"].loc[1, "relation"] = "related"
        with self.assertRaisesRegex(ValueError, "map:1"):
            exec(runtime, env)
        not_applicable = self.ns["validate_snomed_mapping_policy_application"](
            [{**mappings[0], "mapping_status": "candidate_review_required"}], [], bundle)
        self.assertEqual(not_applicable["status"], "not_applicable_no_approved_snomed_mappings")

    def test_published_ulcer_policy_version_fixture(self):
        root = NOTEBOOK.resolve().parents[2] if len(NOTEBOOK.resolve().parents) >= 3 else Path("/")
        location = Path(os.environ.get("S1_PUBLISHED_TERMINOLOGY",
                                      root / "outputs/phase3/sector1/terminology"))
        policy_file = location / "phase3_01_rag_evidence.json"
        if not policy_file.is_file():
            self.skipTest("Historical policy artifact not present in this isolated notebook checkout")
        bundle = json.loads(policy_file.read_text(encoding="utf-8"))
        if bundle.get("evidence_version") != "2026-11-16.cest1":
            self.skipTest("Ulcer expectations are specific to the 2026-11-16.cest1 evidence version")
        self.assertEqual(self.ns["canonical_sha256"](bundle),
                         "c0e821337fac98bcbde12fe5d1fd1ceacf37cff87e670de35bc2f7858e9abc0a")
        rule_rows = next(profile["snomed_concept_policy"]["rules"] for profile in bundle["profiles"]
                         if profile["class_label"] == "ulcer")
        self.assertEqual({(tuple(row["semantic_tags"]), row["relation"]) for row in rule_rows},
                         {(("disorder",), "exact"), (("morphologic abnormality",), "related")})
        # Optional historical replay: these exported rows are not runtime policy.
        crosswalk_file, audit_file = location / "class_crosswalk.json", location / "rag_mapping_audit.json"
        if crosswalk_file.is_file() and audit_file.is_file():
            result = self.ns["validate_snomed_mapping_policy_application"](
                json.loads(crosswalk_file.read_text(encoding="utf-8")),
                json.loads(audit_file.read_text(encoding="utf-8")), bundle)
            self.assertEqual(result["status"], "validated")
            self.assertEqual(result["approved_mappings_checked"], sum(
                row["terminology"] == "SNOMED_CT" and row["mapping_status"] == "approved"
                for row in json.loads(crosswalk_file.read_text(encoding="utf-8"))))


if __name__ == "__main__":
    unittest.main()
