"""Offline regression tests for source-scoped S1 evidence capabilities."""
import ast
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import re
import unittest
from collections import defaultdict


def capability_test_namespace(notebook=None):
    """Load only the notebook definitions needed for these tests, no IO cells."""
    if notebook is None:
        path = Path(os.environ.get("S1_NOTEBOOK", Path(__file__).resolve().parents[1] /
            "phase3_01_terminology_mapping.ipynb"))
        notebook = json.loads(path.read_text(encoding="utf-8"))
    names = {
        "canonical_clean", "canonical_json", "canonical_sha256", "parse_attribute_constraints",
        "validate_attribute_registry", "resolve_terminology_attribute",
        "resolve_observation_attribute", "read_normalized_observation_attributes",
        "normalize_phase2_observation", "normalize_dataset_label",
        "normalize_verified_attributes", "validate_observation_source_snapshot",
        "_oc_json", "_oc_reject_constant", "_oc_unique_object", "_oc_decode",
        "_sc_clean", "_sc_json", "_sc_hash", "_sc_records", "_sc_constraints",
        "_sc_policy_codes", "build_semantic_compositions",
    }
    optional_helpers = {"canonical_attribute_constraints"}
    assignments = {"ATTRIBUTE_REGISTRY", "OBSERVATION_CONTRACT"}
    namespace = dict(copy=copy, hashlib=hashlib, json=json, math=math, re=re,
                     defaultdict=defaultdict)
    found = set()
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        try:
            module = ast.parse("".join(cell["source"]))
        except SyntaxError:
            continue  # Unrelated non-Python notebook commands.
        for node in module.body:
            declared = ({node.name} if isinstance(node, ast.FunctionDef)
                        else {t.id for t in node.targets if isinstance(t, ast.Name)}
                        if isinstance(node, ast.Assign) else set())
            selected = declared & (names | assignments | optional_helpers)
            if selected:
                exec(compile(ast.Module(body=[node], type_ignores=[]),
                             "phase3_01_terminology_mapping.ipynb", "exec"), namespace)
                found |= selected
    if not names | assignments <= found:
        raise AssertionError("Missing S1 test definitions: " + repr((names | assignments) - found))
    return namespace


def capability_test_contract():
    task_names = [
        "finding_identification", "finding_category", "evidence_frame_localization",
        "optional_spatial_localization", "observed_anchor_order",
        "temporal_relative_evidence_localization", "verified_reference_comparison",
        "clinical_visual_quality", "guarded_clinical_sufficiency",
    ]
    return {
        "TASK_SPECIFICATION": [
            {"task": task, "terminology_contract": {"clinical_slots": ["finding"]}}
            for task in task_names
        ],
        "TASK_EVIDENCE_POLICY": {
            task: {"label_without_box": {"expected_policy_code": "A"},
                   "unlabelled_neighbor": {"expected_policy_code": "R"},
                   "not_applicable": {"expected_policy_code": "N"}}
            for task in task_names
        },
    }


class S1CapabilityIdentityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cap_ns = capability_test_namespace()

    def build_fixture(self):
        ns = self.cap_ns
        observations = []
        # Actual normalized observation pathways are used; categorical Size
        # must not be converted to a measurement or mixed with numeric Size.
        for i, value in enumerate([5, 8, "Small", "Large"], 1):
            raw = dict(subject_id=f"s{i}", annotation_id=f"a{i}", ground_truth_ref=f"gt{i}",
                       image_relpath=f"image{i}.jpg", video_key="video1", frame_index=i,
                       source_label="polyp", clinical_group="pathology")
            entry = dict(annotation_id=f"a{i}", attribute="Size", value=value,
                         verification_status="verified", evidence_ref=f"evidence:{i}")
            if isinstance(value, int):
                entry["unit"] = "mm"
            raw["verified_attributes"] = [entry]
            obs, _, audit = ns["normalize_phase2_observation"](
                raw, {"resolved_commit": "a" * 40, "source_catalog_sha256": "b" * 64})
            self.assertEqual(audit, [])
            observations.append(obs)
        cid = observations[0]["dataset_class_id"]

        def mapping(terminology, target, name, *, mapping_id=None):
            return dict(dataset_class_id=cid, normalized_label="polyp",
                        terminology=terminology, target_id=target,
                        target_term=name, mapping_id=mapping_id or f"map:{target}",
                        mapping_status="approved", relation="exact",
                        source_sha256="c" * 64, required_attribute_constraints_json="[]")

        maps = [mapping("MST", "mst:polyp", "Polyp"), mapping("CEST", "cest:polyp", "Polyp")]

        def definition(term, target, attribute, value, kind, locator):
            return dict(terminology=term, term_id=target, attribute=attribute, value=value,
                        value_kind=kind, source_locator=locator, source_sha256="c" * 64)

        # Equal named capability with source-specific meaning.
        attrs = [definition("MST", "mst:polyp", "Size", "xx mm", "measurement_placeholder", "MST!size")]
        attrs.extend(definition("CEST", "cest:polyp", "Size", v, "enumerated", f"CEST!size:{v}")
                     for v in ("Small", "Medium", "Large"))
        # Equal count/status/attribute metadata previously collapsed the two
        # sources (different imported values or locators, same row identity).
        attrs.extend([definition("MST", "mst:polyp", "Type", "Fresh", "enumerated", "MST!type"),
                      definition("CEST", "cest:polyp", "Type", "Red", "enumerated", "CEST!type")])
        # Equal clinical domain and value, but source provenance still differs.
        attrs.extend([definition("MST", "mst:polyp", "Origin", "Unknown", "enumerated", "MST!origin"),
                      definition("CEST", "cest:polyp", "Origin", "Unknown", "enumerated", "CEST!origin")])
        schema = {"ground_truth": {"columns": ["source_label", "annotation_id", "ground_truth_ref",
                                                "clinical_group", "bbox_xyxy", "video_key", "frame_index",
                                                "verified_attributes"]}}
        return capability_test_contract(), maps, attrs, observations, schema

    def build_capabilities(self, fixture):
        contract, maps, attrs, obs, schema = fixture
        enriched, compositions, rows, audit = self.cap_ns["build_semantic_compositions"](
            contract, maps, attrs, obs, schema)
        self.assertEqual(self.cap_ns["_sc_policy_codes"](contract),
                         self.cap_ns["_sc_policy_codes"](enriched))
        self.assertTrue(audit["base_policy_unchanged"])
        self.assertFalse(audit["qa_generated"])
        self.assertEqual(len(rows), len({row["capability_id"] for row in rows}))
        self.assertEqual(audit["evidence_capability_count"], len(rows))
        return rows

    def comparison_by_source(self, rows, attribute):
        candidates = [r for r in rows if r["capability"] == "attribute_comparison:" + attribute]
        return {json.loads(r["detail_json"])["source_context"]["terminology"]:
                (r, json.loads(r["detail_json"])) for r in candidates}

    def test_measurement_and_enumeration_stay_separate(self):
        rows = self.build_capabilities(self.build_fixture())
        size = self.comparison_by_source(rows, "Size")
        self.assertEqual(set(size), {"MST", "CEST"})
        mst, mst_detail = size["MST"]
        cest, cest_detail = size["CEST"]
        self.assertEqual(mst["supported_observation_count"], 2)
        self.assertEqual(cest["supported_observation_count"], 2)
        self.assertNotEqual(mst["capability_id"], cest["capability_id"])
        self.assertEqual(mst_detail["attribute_id"], "lesion_size")
        self.assertEqual(mst_detail["expected_units"], ["mm"])
        self.assertTrue(mst_detail["unit_required"])
        self.assertIsNone(cest_detail["attribute_id"])
        self.assertEqual(cest_detail["enumerated_values"], ["large", "medium", "small"])
        self.assertFalse(cest_detail["unit_required"])
        for row, detail in size.values():
            self.assertEqual(row["status"], "two_or_more_verified_values_available")
            self.assertFalse(row["establishes_model_input_coverage"])
            context = detail["source_context"]
            self.assertTrue(context["target_id"])
            self.assertTrue(context["mapping_id"])
            self.assertEqual(context["mapping_source_sha256"], "c" * 64)
            self.assertTrue(all(d["source_locator"] and d["source_sha256"] == "c" * 64
                                for d in context["definition_domain"]))

    def test_zero_count_sources_do_not_collapse(self):
        rows = self.build_capabilities(self.build_fixture())
        for attribute in ("Type", "Origin"):
            by_source = self.comparison_by_source(rows, attribute)
            self.assertEqual(set(by_source), {"MST", "CEST"})
            mst, _ = by_source["MST"]
            cest, _ = by_source["CEST"]
            self.assertEqual(mst["supported_observation_count"], 0)
            self.assertEqual(cest["supported_observation_count"], 0)
            self.assertEqual(mst["status"], cest["status"])
            self.assertNotEqual(mst["capability_id"], cest["capability_id"])

    def test_identical_repeats_deduplicate_but_new_mapping_is_distinct(self):
        contract, maps, attrs, obs, schema = self.build_fixture()
        baseline = self.build_capabilities((contract, maps, attrs, obs, schema))
        repeated = self.build_capabilities((contract, list(reversed(maps)) + [copy.deepcopy(maps[0])],
                                            list(reversed(attrs)) + [copy.deepcopy(attrs[0])], obs, schema))
        self.assertEqual(baseline, repeated)
        other = dict(maps[0], mapping_id="map:new-review", relation="compositional",
                     required_attribute_constraints_json='[{"attribute":"Type","value":"Fresh"}]')
        separate = self.build_capabilities((contract, maps + [other], attrs, obs, schema))
        self.assertEqual(len(separate), len(baseline) + 3)
        matched = [json.loads(r["detail_json"])["source_context"]
                   for r in separate if r["capability"] == "attribute_comparison:Size"]
        self.assertEqual({p["mapping_id"] for p in matched},
                         {maps[0]["mapping_id"], maps[1]["mapping_id"], other["mapping_id"]})
        new_context = next(p for p in matched if p["mapping_id"] == other["mapping_id"])
        self.assertEqual(new_context["mapping_constraints"], [{"attribute": "Type", "value": "Fresh"}])
