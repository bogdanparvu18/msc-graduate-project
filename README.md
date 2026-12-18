# Capsule-Endoscopy MMVQA with Grounded Clinical Decision Support

## Executive workflow summary

This project investigates when a vision-language model (VLM) can answer a question about capsule-endoscopy images, identify the visual evidence for its answer and recognize when that evidence is insufficient. It uses Kvasir-Capsule to build a multimodal visual question answering (MMVQA) benchmark. The intended application is clinician review. Diagnosis and treatment decisions remain outside the project scope.

**Research question.** How do domain-specific adaptation, multimodal retrieval and deterministic guardrails affect answer accuracy, visual grounding, generalization to unseen videos and the ability to withhold unsupported answers?

| Stage | Status as of 18 December 2026 | Evidence |
| --- | --- | --- |
| Phase 1 | Generic VQA baselines evaluated on ChartQA | [Experiment reports](outputs/phase1/reports/) |
| Phase 2 | Visual inputs prepared and delivered. 251,385 ordered recipes across 13 variants | [Sector 8 report](outputs/phase2/sector8/README.md) |
| Phase 3, Sector 1 | Terminology and evidence rules published against the December S8 export | [Publication pointer](outputs/phase3/sector1/latest.json) |
| Phase 3, Sector 2 | Question generation and validation implemented for seven tasks. A full QA release for the current inputs remains pending | [Generation notebook](notebooks/phase3/phase3_02_grounded_question_generation.ipynb) |
| Phase 3, Sector 3 | Split assignment and final benchmark construction planned | [Benchmark design](#planned-sector-3--benchmark-construction-and-split-assignment) |
| Phases 4–8 | Model comparisons, retrieval, interpretation, review safeguards and evaluation planned | [Experiment design](#phase-4--build-the-medical-model-stack) |

## Problem statement

A question can be easy for the wrong reason. If a collage always puts the annotated frame in the middle, a model can select that position without recognizing the finding. Conversely, a clearly labelled finding can lack the measurements needed to answer a question about its size. The benchmark must control both what the model can see and what the annotations can establish.

### Example questions

| Example | Evidence needed to score an answer |
| --- | --- |
| What is one finding in `image_1`? | A verified label linked to the displayed image. |
| Which clinical group does the dataset assign to the finding in `image_1`? | An unambiguous dataset category for the depicted finding, withheld from the model. |
| Among the displayed numbered frames, which is the earliest frame showing the pylorus? | At least two distinct verified pylorus anchors in one video and a reliable order for the displayed frames. Evaluation is limited to observed evidence. |
| What is the diameter of this ulcer in millimetres? | A verified measurement linked to that ulcer. The current export lacks this evidence, so the question is excluded from scored measurement tasks. |

## Main contribution

The benchmark links each candidate answer to source annotations, an operation on those observations and the ordered images a respondent sees. A language model can vary the phrasing while the evidence determines the reference answer. This separation makes it possible to audit a disputed answer, trace a panel back to its source frame and identify questions that disclose their own answers.

The planned experiments compare the same questions under controlled changes to the model, retrieval and guardrails. Two split protocols distinguish performance on unseen visual evidence from generalization to entirely unseen source videos.

## Project workflow

### Phase 1 — Establish the Generic VQA Baseline on ChartQA

Phase 1 tests whether models can read structured visual content, extract chart values, perform numerical reasoning and return short, machine-readable answers under consistent prompts. The experiments also measure runtime and hardware compatibility.

#### ChartQA

ChartQA is used to evaluate stronger visual, numerical, and logical reasoning over charts. It contains both human-authored and automatically generated questions and requires models to combine visual information with relationships between chart values.

#### Models Evaluated in Phase 1

The Phase 1 model stack is divided into two groups.

##### A. Chart-Specialist and Structured Visual-Reasoning Models

These models are evaluated as specialized baselines for chart understanding and structured visual reasoning. They are not considered primary candidates for capsule-endoscopy interpretation.

* **Pix2Struct** — evaluated as a baseline for visually situated language tasks and structured visual layouts. Its role is to test whether a specialized encoder-decoder model can answer questions over charts and other image-based structured content.

* **DePlot** — evaluated as a chart-to-table and chart-understanding baseline. Its primary strength is transforming visual chart information into a structured textual representation that can support downstream question answering.

* **MatCha** — evaluated as a chart reasoning baseline designed to combine visual chart understanding with mathematical and numerical reasoning.

These models establish specialized chart-oriented baselines, but they are not expected to transfer effectively to lesion identification or capsule-endoscopy image interpretation.

##### B. General Multimodal Vision-Language Models

These models are evaluated as stronger general-purpose multimodal baselines and may be carried forward into the later medical phases.

* **Qwen2.5-VL** — evaluated because of its capabilities in image and video understanding, visual grounding, object localization, chart interpretation, and structured visual reasoning. These capabilities may later support capsule-endoscopy tasks involving frame-level analysis, temporal context, localization, and evidence grounding.

* **InternVL 2.5** — evaluated as a competitive open multimodal baseline for broad visual-language understanding and reasoning. Its performance is compared with Qwen2.5-VL to identify which general-purpose model provides the stronger foundation for later medical evaluation.

#### Scope of Phase 1

The five [ChartQA reports](outputs/phase1/reports/) document the generic baselines. Medical-domain evaluation begins in Phase 4, after the capsule-endoscopy benchmark and its splits are fixed.

#### Phase 1 outputs

The reports cover model predictions, exact and numerical matching, inference time, hardware compatibility and error analysis. They provide a reference for selecting general-purpose models. Performance on charts cannot establish a model's ability to interpret capsule-endoscopy findings.

---

### Phase 2 — Medical data engineering and visual input preparation

This phase builds a structured medical data lake and reproducible visual inputs from capsule-endoscopy data before constructing a validated question-answer benchmark. The primary dataset is Kvasir-Capsule, which contains capsule-endoscopy videos, labelled images, medically verified finding classes, bounding-box annotations, video identifiers, and frame numbers. The purpose is to transform the original dataset files into a clean, searchable and traceable evidence layer, including standardized visual derivatives linked to their verified sources.

The pipeline covers the following steps.

- download Kvasir-Capsule
- organize images, videos, metadata, labels, and bounding boxes
- extract frames from videos
- clean file paths and IDs
- map each frame to its label and video source
- normalize labels into broader clinical categories
- generate crops, overlays, temporal collages and evidence panels from verified sources
- preserve source-to-product provenance and verify persisted artifacts
- prepare ordered visual input recipes for later QA generation and validation

Kvasir-Capsule provides 47,238 labelled image files across 14 classes, together with 117 source videos. In the current Sector 1 audit, those labelled image files represent 47,229 distinct frames because a frame can occur under more than one class. The labelled images include class labels and bounding-box metadata, while the source videos provide temporal context around the labelled findings. Many frames in the source videos remain unlabelled.

#### Implemented Sector 1: ingestion and dataset audit

[Sector 1 notebook](notebooks/phase2/phase2_01_ingestion.ipynb) provisions the raw dataset, normalizes metadata and finding labels, builds stable matching keys, derives bounding-box fields, removes exact annotation duplicates, and audits the correspondence between physical labelled images and metadata.
The current audit defines 22 validation rules that help identify unstable or conflicting image keys, ambiguous frame and class mappings, missing matches between images and metadata, multiple physical files for the same frame and class, exact duplicate annotation rows, invalid bounding boxes, and unexplained differences between file, frame, and annotation counts. The last audit shown in the notebook contains 47,248 raw annotation rows, 47,239 cleaned annotation rows, 47,238 physical labelled image instances, 47,229 distinct labelled frames, nine multi-class frames, one frame–class group with multiple non-identical annotations, and zero invalid bounding-box rows. These are measured audit results, not hardcoded validation targets.
Sector 1 outputs on GitHub are organized under [`outputs/phase2/sector1/`](outputs/phase2/sector1/).

The full saved audit on Google Drive contains nine tables plus its catalog. `metadata_clean.parquet` and `physical_image_inventory.csv` are retained on Drive and excluded from this GitHub publication. 

The GitHub push cell refreshes a clean repository checkout and compares source and destination SHA-256 content hashes for every eligible file. Identical files are skipped; absent or changed files are published. The source audit tables must match the hashes declared in their catalog, and all selected changes, including a changed catalog, are committed together. Existing filenames are therefore eligible for updates when their contents differ.
The saved-audit loader verifies the catalog, file checksums, schemas and validation results before reusing saved outputs. This verifies output integrity; it does not establish whether the raw dataset has changed. After changes to raw data or processing rules, explicitly rebuild the audit with `force_rebuild=True`, then restore False for ordinary reuse.

#### Implemented Sector 2: video validation and frame alignment

[Sector 2 notebook](notebooks/phase2/phase2_02_video_frame_validation.ipynb) builds the video inventory, audits frame counts through complete decoding, and checks the correspondence between annotated images and their source video frames using structural similarity (SSIM). It evaluates candidate frame offsets and applies similarity, ambiguity, and within-video consistency rules to produce aligned metadata with verified zero-based frame indices.

The current saved audit covers **117 videos** and records **4,765,114 decoded frames**, retaining an unresolved difference of **23,610 frames** from the published dataset reference. Alignment accepts **47,238 image-to-video mappings**, preserving all **47,239 annotation rows**, with **zero exclusions** under the configured rules.

Processing uses NVIDIA GPU acceleration, parallel execution, CPU fallback, and per-video checkpoints. SHA-256 checks verify input tables and saved reports, while cache fingerprints detect changes to source-file identities and processing libraries that require recalculation. Completed outputs, configuration snapshots, and audit evidence are published under [`outputs/phase2/sector2/`](outputs/phase2/sector2/). Alignment acceptance establishes technical image-to-video correspondence under the configured rules; it does not independently validate clinical labels.

#### Implemented Sector 3: clinical taxonomy and labelled-frame manifest

[Sector 3 notebook](notebooks/phase2/phase2_03_labelled_frame_manifest.ipynb) combines cleaned annotations with verified alignment results to build a labelled-frame manifest, a video manifest, and clinical-label coverage reports. Pure table transformations preserve annotation identities and alignment provenance, validate frame indices and bounding boxes, and measure class support without repeating video decoding or SSIM alignment.

The current outputs retain **47,239 annotations across 47,229 distinct frames**, covering **43 labelled videos**, **14 finding classes**, and **9 clinical groups**. Spatial validation identifies **4,127 usable bounding boxes** and flags **108 out-of-bounds boxes** while preserving their annotation rows. Class-coverage reports highlight findings with limited video-level support for subsequent split design.

SHA-256 input checks, transformation caching, and verified persistence support reproducible execution. Manifests, reports, and configuration snapshots are published under [`outputs/phase2/sector3/`](outputs/phase2/sector3/), with results and scope documented in the [Sector 3 executive report](outputs/phase2/sector3/README.md).

#### Implemented Sector 4: frame splits and domain-adaptation references

[Sector 4 notebook](notebooks/phase2/phase2_04_video_split_and_domain_adaptation.ipynb) partitions **47,229 distinct labelled frames** into reproducible train, validation, and test sets, targeting **70% / 15% / 15%** proportions with all **14 finding classes represented in every split**. Each frame and all its annotations retain one assignment, while videos may participate in multiple splits.

The sector also generates **185,755 unlabelled frame references from 74 videos** for subsequent domain adaptation, excluding every video containing validation or test frames. 

SHA-256 verification, transformation caching, and automatic recovery of missing or invalid outputs support reproducibility. Manifests, reports, and configuration snapshots are published under [`outputs/phase2/sector4/`](outputs/phase2/sector4/), with results and scope documented in the [Sector 4 executive report](outputs/phase2/sector4/README.md).

#### Implemented Sector 5: finding segments and temporal supervision

[Sector 5 notebook](notebooks/phase2/phase2_05_finding_segments_and_temporal_supervision.ipynb) organizes **47,239 verified annotations from 43 videos into 22,220 finding segments**, grouping temporally adjacent frames of the same finding class while preserving every annotation and its existing train, validation, or test assignment. Each segment receives a reproducible identifier, observed frame limits, and a representative verified frame.

The current outputs contain **13,378 single-frame segments** and **8,842 multi-frame weak-supervision candidates**, with all **14 finding classes represented in every split**. Observed segment limits describe available evidence; they do not establish exact clinical onset, offset, or continuous finding visibility.

SHA-256 verification, processing signatures, and recovery of missing or corrupt S5 outputs support reproducibility. Manifests, reports, and configuration snapshots are published under [`outputs/phase2/sector5/`](outputs/phase2/sector5/), with results and scope documented in the [Sector 5 executive report](outputs/phase2/sector5/README.md).

#### Implemented Sector 6: temporal context extraction and image provenance

[Sector 6 notebook](notebooks/phase2/phase2_06_temporal_context_images.ipynb) constructs temporal context around the representative verified frames of **22,220 finding segments**, including **13,378 single-frame segments**. It reuses official labelled images and extracts additional context frames from source videos through NVIDIA NVDEC, preserving annotation identities, frame mappings, and image provenance.

The [published run](outputs/phase2/sector6/reports/summary.json) contains **110,666 in-bounds temporal references**, supported by **61,329 audited image files**, including **18,889 extracted images**, with **zero missing or unreadable references**. Context generation retains all planned in-bounds frames regardless of inherited split assignments. Upstream splits remain provenance metadata; final train, validation, and test assignment is deferred. Unlabelled context does not imply a normal finding or continuous visibility of the target condition.

Processing runs on the local Colab SSD, with parallel staging and SHA-256 verification against upstream artifacts committed in GitHub. Extracted images and provenance sidecars are persisted on Drive with source-to-destination hash verification. Manifests, image hashes, audit reports, schemas, and configuration are published under [`outputs/phase2/sector6/`](outputs/phase2/sector6/), allowing subsequent sectors to verify both metadata and image integrity. Further workflow details are documented in the [Sector 6 executive report](outputs/phase2/sector6/README.md).

#### Implemented Sector 7: image quality control and verified source integrity

[Sector 7 notebook](notebooks/phase2/phase2_07_image_quality_control.ipynb) evaluates labelled images from S5 and temporal context images from S6, computing readability, dimensions, brightness, contrast, blur, exposure, and specular-reflection metrics. Each distinct image file is analysed once, and its QC results are attached to every associated annotation and temporal reference without changing their original semantics.

The current outputs cover **66,127 image files representing 66,118 distinct physical frames**, preserving **47,239 labelled annotation rows** and **110,666 temporal references**, with **zero unreadable images or unresolved references**. All images were decoded and processed using NVIDIA GPU acceleration. Final split assignment and statistical quality-threshold calibration remain deferred; technical readability does not establish clinical quality or readiness for model training.

Processing uses local Colab SSD staging, parallel source verification, and resumable QC checkpoints. Generated outputs are saved and validated on the SSD, then uploaded directly through the Google Drive API, which confirms matching file sizes and SHA-256 checksums before completion. GitHub publication also reads directly from the SSD. QC manifests, enriched source manifests, audit reports, schemas, and configuration are published under [`outputs/phase2/sector7/`](outputs/phase2/sector7/), with results and scope documented in the [Sector 7 executive report](outputs/phase2/sector7/README.md).

#### Implemented Sector 8: visual input preparation and verified archive delivery

The [Sector 8 notebook](notebooks/phase2/phase2_08_visual_input_preparation.ipynb) preserves originals by reference and generates ten types of JPEGs. These include crops, overlays, paired views, temporal sequences, observed-anchor panels, quality panels, reference comparisons and combined panels. The [17 December export](https://github.com/bogdanparvu18/msc-graduate-project/commit/4cbfefd4c2935fe7b92f11fd619a95fd173551fc) records the following results.

| Measure | Published count |
| --- | ---: |
| Source paths / distinct eligible physical frames | 66,127 / 66,118 |
| Derived JPEGs / total visual records including originals | 153,436 / 219,563 |
| Ordered links from visual records to sources | 654,441 |
| Annotation-based subjects / benchmark input recipes | 47,239 / 251,385 |
| Input variants / shared-source groups | 13 / 232 |

**Why change the temporal inputs?** All 21,936 original five-frame `temporal_collage` images put the S7 target in the middle. Removing the visible target marker would still leave a positional shortcut. S8 retains this baseline for comparison and adds two variants.

| Variant | Selection and purpose | JPEGs | Recipes |
| --- | --- | ---: | ---: |
| `temporal_numbered` | Render 22,220 original selections with local captions and add 125 recovery views for uncovered remainders. | 22,345 | 22,345 |
| `temporal_window` | Within each video, rank eligible frames by a stable BLAKE2b hash in blocks where the last and first source indices differ by at most 120. Group by fives independently of the label and restore chronological order before display. | 12,890 | 12,232 |

Local captions start at `Frame 1` in each image. The manifests retain the video, physical frame, original index and index gaps. Together the new variants give all 66,118 eligible physical frames visible local numbers, including 855 previously unnumbered frames. The 658 windows without an annotated subject remain available as visual context. They have no benchmark recipe and cannot be treated as verified negatives.

In the [S8 position audit](outputs/phase2/sector8/README.md#why-add-a-new-temporal-product), the only labelled frame in a five-frame window could occupy any of the five positions. Among 869 such windows, the counts by position were 296, 59, 111, 123 and 280. These counts describe where annotations occur, without measuring model accuracy. Adjacent index gaps also varied in 12,884 windows, so local numbers support questions about displayed order. They cannot establish duration, continuous visibility or clinical progression.

S8 supports Colab and Jupyter on RunPod. The saved RunPod execution used SSD staging, hybrid CPU/GPU JPEG decoding and SHA-256 verification. The [delivery report](outputs/phase2/sector8/reports/sector8_archive_delivery.json) records **32 of 32 verified Drive objects** comprising ten TAR archives and 22 metadata files. The [GitHub storage index](outputs/phase2/sector8/configs/sector8_github_storage.json) identifies the direct files and ordered binary parts required to reconstruct the metadata. The image archives remain in Drive.

[Sector 8 executive report](outputs/phase2/sector8/README.md) · [Published outputs](outputs/phase2/sector8/)

#### Phase 2 handoff

A recipe specifies ordered visual inputs and can reuse products across tasks. It does not establish a question, answer or final split. S8 records `training_ready=false`. Historical S4 splits remain available for provenance. Phase 3 must use the current shared-source groups when assigning benchmark splits.

Kvasir-Capsule lacks complete frame-by-frame labels and patient notes. Technical QC measurements cannot establish clinical visibility or evidence sufficiency on their own. Terminology definitions, generated questions and curated references must remain distinguishable from patient-specific observations.

---

### Phase 3 — Construct and validate the medical QA benchmark

#### Implemented Sector 1: clinical terminology mapping and evidence contract

The [Sector 1 notebook](notebooks/phase3/phase3_01_terminology_mapping.ipynb) resolves the S8 publication and verifies the reconstructed files on the VM. The [18 December run](outputs/phase3/sector1/metadata/20261218T211717_786720Z/reports/summary.json) consumed [S8 revision `4cbfefd`](outputs/phase3/sector1/metadata/20261218T211717_786720Z/results/phase2_source_snapshot.json) and verified the inputs for all **251,385 recipes**. It linked **47,239 annotations on 47,229 distinct labelled frames** across 14 classes to the source evidence. The [publication pointer](outputs/phase3/sector1/latest.json) identifies the verified release for downstream consumers. The [November S1 report](outputs/phase3/sector1/README.md) documents the earlier 11-variant run.

The [class crosswalk](outputs/phase3/sector1/metadata/20261218T211717_786720Z/results/class_crosswalk.json) contains 55 mappings across MST 3.0, CEST 2005, SNOMED CT Canadian Edition and the 2019 capsule vascular nomenclature supplement. The project mapping policy approved 48, rejected one and left six unmapped. Only interchangeable terms in the [approved vocabulary](outputs/phase3/sector1/metadata/20261218T211717_786720Z/results/approved_class_synonyms.json) can stand in for a class label. Mapping approval concerns terminology. The report records `human_reviewed=false`.

The [coverage matrix](outputs/phase3/sector1/metadata/20261218T211717_786720Z/results/coverage_contract.json) contains **9 tasks × 13 input variants × 9 evidence states = 1,053 combinations**. The policy marks 200 as `applicable`, 523 as `not_applicable` and 330 as `review_required`. An applicable combination still needs specific images and annotations that satisfy the rule. The [binding contract](outputs/phase3/sector1/metadata/20261218T211717_786720Z/results/sector2_binding_contract.json) exposes `require_eligible(...)` to check a specific recipe, task, evidence state and supporting annotation IDs. S1 published 4,895 terminology binding rows and [203 semantic composition declarations](outputs/phase3/sector1/metadata/20261218T211717_786720Z/results/semantic_compositions.json). S1 executed none of these compositions and generated zero QA pairs. Question generation is a separate S2 step.

#### Evidence availability and deterministic answerability

The coverage matrix asks whether a question type is allowed in principle. The [evidence capability table](outputs/phase3/sector1/metadata/20261218T211717_786720Z/results/phase2_evidence_capabilities.json) asks what the current source observations can support. Each row pairs one class with one capability. The `supported_observation_count` field reports how many observations meet that prerequisite. In **106 of 158 rows**, that count is zero because the required evidence is unavailable. It says nothing about whether a finding is absent from the image.

| Evidence checked | Rows | Rows with support | Rows with zero support |
| --- | ---: | ---: | ---: |
| Verified finding label | 14 | 14 | 0 |
| Original dataset category | 14 | 14 | 0 |
| Spatial reference from a source box | 14 | 10 | 4 |
| Positive frames in videos with at least two same-finding anchors | 14 | 14 | 0 |
| Verified size, grade, shape or severity | 56 | 0 | 56 |
| Attribute comparisons | 46 | 0 | 46 |
| **Total capability rows** | **158** | **52** | **106** |

For example, [854 ulcer annotations](outputs/phase3/sector1/metadata/20261218T211717_786720Z/results/phase2_classes.json) have a source bounding box. A spatial question can use that box once its coordinates are checked against the displayed image. The width of a box in pixels cannot establish the ulcer's diameter in millimetres. A terminology entry can define *shape* without recording the shape of any particular ulcer.

The [inventory audit](outputs/phase3/sector1/metadata/20261218T211717_786720Z/reports/phase2_inventory_summary.json) records `not_provided` for the optional clinical attributes on all 47,239 annotations. An attribute comparison requires two distinct observations with verified values and compatible units where applicable. Likewise, the 55 same-video polyp anchors are a source inventory. A temporal question still needs the required anchors in the images actually shown.

#### Implemented Sector 2: grounded question generation and validation

The [generation notebook](notebooks/phase3/phase3_02_grounded_question_generation.ipynb) implements seven tasks using [V14 grammar and semantics contracts](outputs/phase3/sector2/contracts/v14/). They cover finding identification, dataset category, evidence-frame localization, optional spatial localization, verified reference comparison, observed anchor order and relative temporal localization. Clinical visual quality and guarded clinical sufficiency remain subject to review in S1.

1. **Inventory.** Verify the S1 release and its matching S8 inputs. Check the concrete evidence and store eligible instances in SQLite. The `inventory_only` mode makes no LLM calls.
2. **Reference answer.** Compute the answer and supported alternatives from the verified observations. Keep the answer and supporting annotation IDs private.
3. **Wording.** Ask the LLM to phrase a question within the permitted scope. Record the request, response and retries for each instance.
4. **Validation.** Parse the proposed question independently using the task grammar and, where available, spaCy dependency analysis. Compare the interpretation with the intended operation, referents, cardinality and disclosure rules. Record `accepted`, `review` or `rejected` with the reason.

[Offline engine tests](notebooks/phase3/phase3_02_offline_engine_tests.ipynb) · [Article-validation flow](outputs/phase3/mindmaps/article_validation_flow.md)

**Release boundary.** The saved S2 trial examined 216,808 recipes from an earlier S8 inventory. It identified 514,435 eligible instances and recorded 4,578 distinct drafts. The [earlier deterministic generation experiment](notebooks/phase3/phase3_01_deterministic_qa_generation.ipynb) recorded 1,352,626 candidate QA presentations. These historical counts describe different stages and cannot be used as the final benchmark size for the December export.

[PR #73](https://github.com/bogdanparvu18/msc-graduate-project/pull/73), open at the time of this snapshot, updates S2 to validate local captions against the displayed position and `local_frame_id` while retaining `frame_index` for source chronology. The isolated caption check on [revision `122327d`](https://github.com/bogdanparvu18/msc-graduate-project/commit/122327df4725f1c2bc4f2e1e80a7a814b850c493) passed for all 34,577 new recipes (22,345 `temporal_numbered` and 12,232 `temporal_window`). This check covers caption consistency only. A full generation and validation run against the current S1 release remains pending.

#### Planned Sector 3 — Benchmark construction and split assignment

The benchmark will assign source groups before producing the final QA sets. Each record will link the question and private reference answer to the task, evidence state, ordered images, supporting observations, operation, validation result and split. All variants of shared evidence stay together.

| Protocol | Assignment rule | What the evaluation measures |
| --- | --- | --- |
| Evidence-disjoint | Keep each of the 232 S8 shared-source components intact. Components connect physical frames, identical source bytes and evidence used together in products or recipes. | Generalization to unseen evidence. Different frames from a video may occur in different splits. |
| Source-video-disjoint | Also join components sharing any source video, including transitive links, before assignment. | Generalization to videos unseen during training. |

For each protocol, audit frame, hash and video overlap, publish per-class and per-task support and record any classes that cannot occur in every split. The [class inventory](outputs/phase3/sector1/metadata/20261218T211717_786720Z/results/phase2_classes.json) shows that all 55 labelled polyp frames come from one video. A video-disjoint split can place that video in only one partition.

A separate evaluation set will distinguish cases that warrant an answer, a request for specific additional evidence or abstention. These are model decisions. The S2 validation verdicts describe the quality of generated questions. Missing annotations alone cannot establish a negative example.

---

### Phase 4 — Build the medical model stack

The first medical experiments will compare general-purpose VLMs (Qwen2.5-VL and InternVL 2.5) with medical models (MedGemma 1.5-4B, Lingshu-I-8B and Hulu-Med-7B). These are candidates. The ChartQA results inform model selection but provide no measure of clinical performance.

At inference, each model receives the question, the ordered images and the public instructions needed to interpret the task and return a structured prediction. The evaluator keeps the reference answer, source labels, category assignments, target positions, annotation IDs and reference coordinates private. A question may name the finding to be localized. It must leave the location for the model to infer. Crops and overlays that reveal a target require a separate assisted condition and cannot be scored as unaided localization.

#### Planned experiment matrix

Within each split protocol, use the same held-out question IDs and visual inputs for each comparison. Keep the backbone, decoding settings and output format fixed when testing one intervention. Tune prompts, thresholds and model selection on validation data. Use the training split alone for parameter updates.

| Experiment | Configuration | Comparison |
| --- | --- | --- |
| E1 | Frozen VLM, zero-shot | Establish performance with the basic task instructions. |
| E2 | Frozen VLM, refined prompt | Compare with E1 to measure the effect of prompting. |
| E3 | Fine-tuned VLM, E2 prompt | Compare with E2 to measure domain adaptation using LoRA or QLoRA. |
| E4 | E2 with retrieval | Compare with E2 to measure retrieval gains for a frozen model. |
| E5 | E3 with the same retrieval setup | Compare with E3 for retrieval gains and with E4 for adaptation gains. |
| E6 | E5 with deterministic guardrails | Compare with E5 to measure changes in unsupported answers, coverage and selective risk. |

Phase 4 covers E1–E3. Each prediction will record the answer, cited image or panel IDs, any requested localization and uncertainty. The [Phase 4 JSON example](output_p4.json) illustrates a draft output format. The examples for Phases 4–7 are design sketches and may contain fields reserved for offline analysis.

---

### Phase 5 — Add retrieval and multimodal grounding

E4 and E5 introduce retrieval-augmented generation (RAG). The [retrieval plan](DRAFT_IDEAS.md) compares a question-only query (`RAG-T`), a visual query (`RAG-V`) and a joint question–image query (`RAG-MM`) against the corresponding model without retrieval. Use the same permitted corpus, relevance judgments and retrieval budget across these comparisons. Learned fusion and additional temporal context are optional follow-up experiments.

Build each index from training evidence and approved external references. Exclude held-out cases, their derivatives and any metadata that discloses their answers. Audit retrieved items against the active split rules and log their provenance. A retrieved definition may explain a term. A similar case cannot establish what is visible in the current patient's frames.

[Phase 5 output example](output_p5.json)

---

### Phase 6 — Clinical finding interpretation engine

The interpretation layer will normalize predicted terms against the approved vocabulary, resolve citations to displayed images and check whether the predicted location or temporal relation is well formed. Keep the raw prediction alongside the normalized result so that errors remain traceable.

For example, two frames may show the same finding at two observed positions. The interpretation can report which appeared earlier. It cannot infer continuous visibility between those frames, the onset of disease or its progression. Only the offline evaluator can compare the prediction with the hidden annotations.

[Phase 6 output example](output_p6.json)

---

### Phase 7 — Guarded Clinical Review Recommendation

E6 will apply deterministic rules to the question, visible evidence, citations and model output. The rules will check the requested scope, required evidence, valid identifiers, consistency and uncertainty. They must operate without access to the answer key.

| Decision | Example |
| --- | --- |
| `answer` | The response identifies a displayed frame, cites it and satisfies the task's evidence requirements. |
| `request_more_evidence` | A question compares two panels but only one was supplied. Request the missing panel explicitly. |
| `abstain` | A question asks for a physical measurement and the available material supplies no scale or verified measurement. |

Record the reason for each decision and any need for clinician review. A request must identify evidence that could resolve the question. Unresolved cases remain available for human review. The system does not clear patients from review, prescribe treatment or issue a final diagnosis.

[Phase 7 output example](output_p7.json)

---

### Phase 8 — Evaluation and Safety Validation

Report E1–E6 separately for the evidence-disjoint and source-video-disjoint protocols. Break results down by task, class and visual variant, with sample counts and uncertainty intervals. Keep unsupported or missing classes visible in the report.

| Evaluation question | Planned measures |
| --- | --- |
| Is the answer correct? | Task-specific accuracy, accepted-answer matching and macro F1 for classification. |
| Does the cited evidence support it? | Citation precision and recall, displayed-frame and order accuracy, and bounding-box intersection over union for spatial tasks. |
| Did retrieval find relevant evidence? | Recall@K and mean reciprocal rank, evaluated separately from answer accuracy. |
| Does the model know when to answer? | Precision and recall for each decision, calibration, unsupported-answer rate and a risk–coverage curve. |
| Can simple shortcuts explain the result? | Compare with text-only, fixed-position and nearest-numbered-frame baselines on the same eligible questions. |

**Coverage** is the fraction of evaluated questions answered. **Selective risk** is the fraction of those answers that are wrong. Compare systems at matched coverage and report requests and abstentions separately. A model that never answers has zero coverage and undefined selective risk.

Audit malformed outputs, incorrect citations, evidence leakage and unsupported clinical claims. Compare the raw and guarded predictions on the same cases. Count both the errors the rules catch and the correct answers they suppress.

## Implementation

The Python notebooks use versioned data contracts, manifests and explicit validation steps. Preserve source identifiers, file hashes, transformation parameters and run metadata so that an evaluation result can be traced back to its visual evidence and reproduced.

## References

- [Kvasir-Capsule](https://www.nature.com/articles/s41597-021-00920-z)
- [ChartQA](https://arxiv.org/abs/2203.10244)
- [Qwen2.5-VL](https://arxiv.org/abs/2502.13923)
- [InternVL](https://arxiv.org/abs/2412.05271)
- [LLaVA](https://arxiv.org/abs/2304.08485)
- [LLaVA-Med](https://arxiv.org/abs/2306.00890)
- [Med-Flamingo](https://arxiv.org/abs/2307.15189)
- [Kvasir-VQA / Kvasir-VQA-x1](https://arxiv.org/abs/2409.01437) / [Kvasir-VQA-x1](https://arxiv.org/html/2506.09958v1)
