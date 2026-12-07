# Capsule-Endoscopy MMVQA with Grounded Clinical Decision Support

## Executive workflow summary 

A clinician or medical researcher asks a natural-language question about capsule-endoscopy evidence, and the system retrieves and reasons over capsule-endoscopy frames, short frame sequences, visual finding annotations, temporal context, metadata, and structured labels to produce an evidence-grounded answer, a clinical finding interpretation, and a guarded decision-support recommendation.

The system performs the following: 

1. Understand the user’s natural-language medical question.
2. Retrieve relevant capsule-endoscopy evidence.
3. Fuse visual and structured medical evidence.
4. Reason over the evidence.
5. Return a grounded answer with confidence and evidence references.
6. Convert the answer into a clinical finding interpretation.
7. Map the finding interpretation to guarded decision-support outputs.
8. Apply medical safety checks before any recommendation:
   - confidence threshold
   - evidence sufficiency
   - clinical guardrails
   - human-clinician review
9. The system does not make autonomous diagnoses or treatment decisions.

## Problem statement
Capsule endoscopy produces large volumes of visual data that are difficult and time-consuming to review manually. A single examination may contain thousands of frames, while clinically important findings may appear only briefly, across a small number of frames, or in visually subtle forms. This creates a challenging workflow for clinicians, who must identify relevant frames, interpret possible abnormalities, compare findings across temporal context, and decide whether further review or action is needed.

Existing computer-aided systems can support classification or detection, but they often do not provide natural-language, evidence-grounded explanations. Generic multimodal models may describe visual content, but they are not automatically reliable for medical interpretation unless their answers are grounded in verified evidence, constrained by medical guardrails, and evaluated against expert-labeled data.

This project addresses that gap by proposing a medical multimodal question-answering system for capsule endoscopy. The system accepts natural-language medical questions, retrieves relevant capsule-endoscopy visual artifacts and structured evidence, produces grounded answers, identifies candidate clinical findings, and returns guarded decision-support recommendations. The goal is not to replace clinicians, but to support faster, more consistent, and more explainable interpretation of capsule-endoscopy evidence.

### Example questions:

 - Is there evidence of bleeding in this frame sequence?
 - Which frames support the finding?
 - Is the abnormality localized or persistent across time?
 - What visual evidence supports this interpretation?
 - Should this case be flagged for clinician review?
 - Is the evidence sufficient, or should the model abstain?

## Main contribution

This project contributes a capsule-endoscopy MMVQA pipeline that transforms Kvasir-Capsule from a labelled visual dataset into a structured medical visual-question-answering benchmark. The main contribution is not only model fine-tuning, but the full evidence-aware workflow: medical visual artifact generation, LLM-assisted QA construction, structured model outputs, retrieval-grounded evidence packaging, clinical finding interpretation, guarded review recommendation, and safety-focused evaluation.

## Project workflow

### Phase 1 — Establish the Generic VQA Baseline on ChartQA

This phase establishes the project’s initial visual question-answering and multimodal reasoning baseline before moving to capsule-endoscopy data.

The objective is not yet medical image interpretation or clinical finding identification. Instead, this phase evaluates whether the selected models can:

* understand structured visual content;
* extract information from charts and visual layouts;
* answer questions requiring visual and numerical reasoning;
* follow consistent prompting instructions;
* produce short, machine-readable answers;
* run reliably within the selected experimental environment.

The results from this phase provide a reproducible non-medical baseline and help identify which general multimodal models are suitable for continued evaluation in the later medical MMVQA phases.

The baseline uses one generic visual question-answering dataset:

#### ChartQA

ChartQA is used to evaluate stronger visual, numerical, and logical reasoning over charts. It contains both human-authored and automatically generated questions and requires models to combine visual information with relationships between chart values.

This makes ChartQA useful for testing whether a model can perform reasoning over visual evidence rather than relying only on basic visual recognition.

### Models Evaluated in Phase 1

The Phase 1 model stack is divided into two groups.

#### A. Chart-Specialist and Structured Visual-Reasoning Models

These models are evaluated as specialized baselines for chart understanding and structured visual reasoning. They are not considered primary candidates for capsule-endoscopy interpretation.

* **Pix2Struct** — evaluated as a baseline for visually situated language tasks and structured visual layouts. Its role is to test whether a specialized encoder-decoder model can answer questions over charts and other image-based structured content.

* **DePlot** — evaluated as a chart-to-table and chart-understanding baseline. Its primary strength is transforming visual chart information into a structured textual representation that can support downstream question answering.

* **MatCha** — evaluated as a chart reasoning baseline designed to combine visual chart understanding with mathematical and numerical reasoning.

These models establish specialized chart-oriented baselines, but they are not expected to transfer effectively to lesion identification or capsule-endoscopy image interpretation.

#### B. General Multimodal Vision-Language Models

These models are evaluated as stronger general-purpose multimodal baselines and may be carried forward into the later medical phases.

* **Qwen2.5-VL** — evaluated because of its capabilities in image and video understanding, visual grounding, object localization, chart interpretation, and structured visual reasoning. These capabilities may later support capsule-endoscopy tasks involving frame-level analysis, temporal context, localization, and evidence grounding.

* **InternVL 2.5** — evaluated as a competitive open multimodal baseline for broad visual-language understanding and reasoning. Its performance is compared with Qwen2.5-VL to identify which general-purpose model provides the stronger foundation for later medical evaluation.

### Scope of Phase 1

Phase 1 is limited to the following models:

* Pix2Struct
* DePlot
* MatCha
* Qwen2.5-VL
* InternVL 2.5

Medical-specialized models are intentionally excluded from this phase because ChartQA do not evaluate medical knowledge or clinical image interpretation. 
More recent medical VLMs, including `MedGemma 1.5-4B`m `Lingshu-I-8B` and `Hulu-Med-7B`, will be evaluated in a later phase using the capsule-endoscopy MMVQA benchmark, where their medical visual reasoning, temporal understanding, evidence grounding, uncertainty handling, and structured output capabilities can be assessed appropriately. Experiments in Phase 1 are be executed in Google Colab using the free NVIDIA T4 environment for smaller or quantized baseline runs and an NVIDIA A100 through Colab Pro for larger, full-precision, or fine-tuning experiments.


### Expected Output

The output of Phase 1 will include:

* model predictions for the selected ChartQA subsets;
* exact-match and numerical-match evaluation results;
* inference-time measurements;
* model execution and hardware compatibility notes;
* structured prediction files;
* qualitative error analysis;
* comparisons between chart-specialist and general multimodal models.

The main purpose of this phase is to establish a controlled and reproducible generic VQA baseline before beginning the medical data-engineering, benchmark-construction, and model-adaptation stages.


---

### Phase 2 — Medical data engineering and visual input preparation

This phase builds a structured medical data lake and reproducible visual inputs from capsule-endoscopy data before constructing a validated question-answer benchmark. The primary dataset is Kvasir-Capsule, which contains capsule-endoscopy videos, labelled images, medically verified finding classes, bounding-box annotations, video identifiers, and frame numbers. The purpose is to transform the original dataset files into a clean, searchable and traceable evidence layer, including standardized visual derivatives linked to their verified sources.

The main objectives would be:

   - download Kvasir-Capsule
   - organize images, videos, metadata, labels, and bounding boxes
   - extract frames from videos
   - clean file paths and IDs
   - map each frame to its label and video source
   - normalize labels into broader clinical categories
   - generate crops, overlays, temporal collages and evidence panels from verified sources
   - preserve source-to-product provenance and verify persisted artifacts
   - prepare ordered visual input recipes for later QA generation and validation

   Kvasir-Capsule provides 47,238 labelled image files across 14 classes, together with 117 source videos. In the current Sector 1 audit, those labelled image files represent 47,229 distinct frames: a frame can occur under more than one class. The labelled images include class labels and bounding-box metadata, while the source videos provide temporal context around the labelled findings. The full videos are not completely frame-by-frame annotated; many frames remain unlabelled.

   #### Implemented Sector 1: ingestion and dataset audit
[Sector 1 notebook](notebooks/phase2/phase2_01_ingestion.ipynb) provisions the raw dataset, normalizes metadata and finding labels, builds stable matching keys, derives bounding-box fields, removes exact annotation duplicates, and audits the correspondence between physical labelled images and metadata.
The current audit defines 22 validation rules that help identify unstable or conflicting image keys, ambiguous frame and class mappings, missing matches between images and metadata, multiple physical files for the same frame and class, exact duplicate annotation rows, invalid bounding boxes, and unexplained differences between file, frame, and annotation counts. The last audit shown in the notebook contains 47,248 raw annotation rows, 47,239 cleaned annotation rows, 47,238 physical labelled image instances, 47,229 distinct labelled frames, nine multi-class frames, one frame–class group with multiple non-identical annotations, and zero invalid bounding-box rows. These are measured audit results, not hardcoded validation targets.
Sector 1 outputs on GitHub are organized under [`outputs/phase2/sector1/`](outputs/phase2/sector1/):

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

[Sector 8 notebook](notebooks/phase2/phase2_08_visual_input_preparation.ipynb) consumes verified S7 outputs to generate region crops, bounding-box overlays, paired evidence panels, temporal collages, observed-anchor progression panels, quality panels, reference-comparison panels and combined panels. Original images are preserved by reference, and every derived product retains its source identities, construction parameters and SHA-256 provenance.

The completed bundle contains **118,201 derived JPEGs** and **66,127 original-image references**, forming **184,328 visual-manifest records**. It prepares **216,808 ordered benchmark input recipes for 47,239 annotation-based subjects**. Recipes can reuse the same images and are not authored question-answer pairs. Final split assignment remains pending, QA validation is not complete and `training_ready=false`. Observed-anchor panels do not establish clinical disease progression, and technical QC metrics do not establish clinical image quality.

Processing uses local Colab SSD staging, NVIDIA JPEG decoding, parallel product construction and hash-verified recovery. New images are delivered as **eight TAR archives**, with image-level membership and SHA-256 references preserved in metadata. The saved export confirms **30 of 30 Drive objects**, comprising eight archives and 22 metadata files. After fresh Drive verification and metadata readback, selected metadata is published under [`outputs/phase2/sector8/`](outputs/phase2/sector8/), using indexed exact-byte parts for large files. Results, input variants and delivery guarantees are documented in the [Sector 8 executive report](outputs/phase2/sector8/README.md).

Phase 2 now covers dataset ingestion and audit, image-to-video alignment, label normalization, finding segments, temporal frame extraction, technical image QC and visual input preparation. Full frames, local crops and contextual panels provide complementary views while retaining the evidence needed to trace each product back to its source. Class-coverage reports expose limited support for rare findings and inform later benchmark design; label normalization does not itself balance the dataset.

The output is a curated medical evidence layer containing source images and references, temporal context, annotations, bounding boxes, quality measurements, derived visual artifacts and ordered input recipes. S4 split assignments remain available as provenance, while **final benchmark train, validation and test assignment remains pending through S6–S8**. Shared-source groups and their variants must stay together during final assignment. Phase 3 consumes these outputs to construct and validate QA samples, determine task eligibility and finalize the benchmark splits; completed visual preparation does not imply a training-ready benchmark.

Kvasir-Capsule does not provide complete clinical visibility, cleanliness or evidence-sufficiency ground truth. The current pipeline records technical metrics such as blur, brightness and contrast; statistical QC calibration and any additional quality validation remain separate requirements. If needed, an additional cleanliness or visibility dataset may be added later. Clinical notes are not available in Kvasir-Capsule. Therefore, the project does not claim to use real patient notes. Any textual layer used later consists of generated clinical-style QA prompts, label definitions, curated terminology, dataset documentation and external medical reference snippets. These support benchmark construction and grounding but do not represent patient-specific clinical notes.

---

### Phase 3 — Construct and validate the medical QA benchmark

Phase 3 uses the ordered visual inputs and annotation evidence prepared in Phase 2, Sector 8 to construct a medical QA benchmark. Sector 1 has published the terminology mappings and the rules for using them. Sector 2 will apply those rules to individual recipes to generate and validate question–answer pairs.

#### Implemented Sector 1: clinical terminology mapping and evidence contract

Sector 1 traced **47,239 annotations across 14 Kvasir-Capsule classes** to their Phase 2 sources. Its crosswalk contains **55 mapping records** across MST 3.0, CEST 2005, SNOMED CT Canadian Edition and the 2019 capsule vascular nomenclature supplement. The project policy approved 48 mappings, rejected one and recorded six as unmapped. For example, a crop labelled *ampulla of Vater* has an exact SNOMED CT mapping to *Structure of ampulla of Vater*. The CEST term *Papilla* and MST term *Major papilla* are approved as related terms. Only wording in the approved interchangeable vocabulary can substitute for the class label in an answer. [Class crosswalk](outputs/phase3/sector1/metadata/20261118T013916_145151Z/results/class_crosswalk.json#L2-L91) · [Approved vocabulary](outputs/phase3/sector1/metadata/20261118T013916_145151Z/results/approved_class_synonyms.json)

The **coverage matrix** records 891 expected decisions across **9 tasks × 11 input variants × 9 evidence states**. Of these, 158 are applicable, 455 are inapplicable and 278 require review. Each row identifies the rule and its reason. For example, finding identification is applicable to a crop with a labelled bounding box. Generating a question for that crop still requires an annotation that supports the answer in the displayed region. The Sector 1 terminology run generated zero QA pairs. [Coverage matrix](outputs/phase3/sector1/metadata/20261118T013916_145151Z/results/coverage_contract.json) · [Sector 1 executive report](outputs/phase3/sector1/README.md)

#### Planned Sector 2: deterministic QA generation from verified evidence

**Architecture mind map:** [Sector 2 article-validation flow](outputs/phase3/mindmaps/article_validation_flow.md), including the original diagram and editable Mermaid source.

1. **Load one verified release.** Resolve the Sector 1 publication through `latest.json`, verify the run manifest and validator module by SHA-256 before import, and load the matching S8 corpus. [Publication pointer](outputs/phase3/sector1/latest.json) · [Validator interface](outputs/phase3/sector1/metadata/20261118T013916_145151Z/results/sector2_binding_contract.json)
2. **Check the actual inputs.** Select applicable matrix rows and call `require_eligible(...)` with the recipe, binding, task, evidence state and supporting annotation IDs. A comparison must identify both displayed operands. Inapplicable cases are skipped and cases requiring review are held for review.
3. **Derive the answer and render the question.** Compute the answer from the verified observations using the task rule. An LLM can propose alternative question templates for review. Deterministic generation uses a fixed, versioned set of accepted templates and a stable selection rule. For the eligible crop above, one template could yield *Which anatomical landmark is shown in the indicated region?* with the canonical answer *Ampulla of Vater*.
4. **Validate and split.** Record which observations support the answer, which operation produced it and which ordered images the model receives. Check repeatability by comparing the generated records across runs with the same inputs, rules and templates. Keep each S8 shared-source group and its variants together when assigning the final train, validation and test splits.

#### Benchmark sample structure

Each planned record links the question and canonical answer to the S8 recipe, ordered visual artifact IDs, task, template version, evidence state, source class, supporting annotations and validation result. Records retain the normalized clinical category and whether the input used an annotation to indicate the region. Spatial tasks also retain the region reference. Temporal and comparison tasks retain the relevant frames, their order and their roles. The model receives the question and its specified visual inputs. The reference answer and annotation evidence are retained for evaluation.

An earlier deterministic generation experiment recorded **1,352,626 candidate QA presentations**. The published Sector 1 terminology run provides the contract for validating future generation. Validation against the published contract, clinical review where required and final grouped split assignment remain pending for the Sector 2 benchmark. [Earlier candidate-generation notebook](notebooks/phase3/phase3_01_deterministic_qa_generation.ipynb)

---

### Phase 4 — Build the medical model stack

In this phase, the project builds the medical multimodal model stack that will be trained, adapted, prompted, evaluated, and compared using the medical MMVQA benchmark created in Phase 3.

The model stack should not be limited to a single model. It should include:

- general multimodal vision-language models-
- medical-adapted multimodal models
- optional region-aware or grounding-aware model components
- a structured output layer
- a medical evidence-grounding evaluator
- a safety and uncertainty layer
- a RAG-ready input/output interface for later integration in Phase 5

The goal is not to build a final clinical diagnosis system. The goal is to build a research-grade medical MMVQA system that can answer questions about capsule-endoscopy visual artifacts, cite available visual evidence, classify possible findings, localize abnormalities, estimate uncertainty, and flag cases for clinician review.

The model created in this phase is not trained to make final clinical decisions. It is trained to answer medical visual questions, ground its answers in the available benchmark evidence, identify possible findings, and support clinician review. The output of the MMVQA system will be formalized in a structured JSON-like format similar to [this example](output_p4.json).


The model stack includes several components.

First, the strongest general multimodal vision-language models carried forward from Phase 1, most likely `Qwen2.5-VL` and `InternVL 2.5`, will be used as general-purpose baselines for medical image-question answering, multi-image and temporal reasoning, visual grounding, localization, and structured answer generation.

Second, the medical-adapted multimodal models such as `MedGemma 1.5`, `Lingshu-I-8B` and `Hulu-Med-7B` will be evaluated as modern medical comparison baselines. These models will help determine whether medical-domain adaptation improves capsule-endoscopy finding identification, temporal interpretation, evidence grounding, uncertainty handling, and structured medical QA performance compared with strong general-purpose VLMs.

Third, the chart-specialist models evaluated in Phase 1— `Pix2Struct, DePlot, and MatCha` —will remain reference baselines only. They provide evidence about generic visual-structure and numerical-reasoning performance, but they will not be treated as primary candidates for capsule-endoscopy interpretation or medical model fine-tuning.

The Phase 4 model stack will focus on comparing:

* `Qwen2.5-VL` as a strong general multimodal baseline;
* `InternVL 2.5` as a competitive general multimodal baseline;
* `MedGemma 1.5` as a compact medical-adapted multimodal baseline;
* `Lingshu-I-8B` as a medical-adapted multimodal baseline for medical visual question answering and structured clinical reasoning;
* `Hulu-Med-7B` as a medical multimodal baseline supporting image, multi-image, and temporal medical inputs.

This comparison will evaluate whether medical-domain adaptation provides measurable improvements over strong general-purpose multimodal models on capsule-endoscopy question answering, finding identification, visual grounding, temporal reasoning, uncertainty handling, and structured output generation.


The models will be trained and evaluated on multiple visual input formats, including single capsule-endoscopy frames, lesion crops, bounding-box overlays, frame-strip timelines, finding-progression panels, quality-control panels, normal-versus-abnormal comparison panels, and multi-panel medical artifacts.

Each model will receive a visual artifact and a natural-language question. It may also receive structured benchmark fields already attached to the sample, such as the artifact type, available evidence references, bounding-box availability, temporal-context availability, quality tag, source label, or normalized clinical category.

At this stage, these fields are supplied directly by the Phase 3 benchmark and are not retrieved dynamically. Phase 4 focuses on model comparison, prompting, fine-tuning, structured JSON generation, evidence-reference prediction, localization, temporal reasoning, uncertainty estimation, and safety-aware output.

Dynamic retrieval from visual indexes, vector databases, medical knowledge graphs, metadata stores, or temporal artifact collections is intentionally excluded from Phase 4. Full retrieval-augmented generation, hybrid retrieval, and multimodal grounding will be introduced in Phase 5.

The expected output is be structured JSON rather than free text. Each output should include the answer, clinical finding, broad clinical category, evidence references, localization information, confidence score, uncertainty reason, decision-support label, and safety flags. This structured format allows the system to be automatically validated and evaluated for answer correctness, evidence grounding, localization accuracy, temporal reasoning, uncertainty handling, JSON validity, and clinical safety.

Training proceeds in stages. 

- At the first stage, candidate models are evaluated zero-shot on the Phase 3 benchmark. This will establish baseline performance before adaptation.
- Second, prompt-engineered baselines is tested to improve JSON compliance, reduce hallucination, and enforce safer medical-answering behavior.
- Third, selected open models are fine-tuned using `LoRA` or `QLoRA` on the benchmark training split. The fine-tuning objective will be multi-task and will include answer generation, evidence prediction, clinical finding classification, broad category classification, localization, temporal-context reasoning, uncertainty estimation, and decision-support label prediction.

The evaluation harness measures several dimensions: answer accuracy, fine-grained clinical label accuracy, broad category accuracy, evidence-reference correctness, localization accuracy, temporal reasoning accuracy, uncertainty and abstention accuracy, JSON validity, schema compliance, and clinical safety.

The model will be penalized for unsupported medical claims, invented patient history, invented symptoms, treatment recommendations, prognosis claims, or final clinical decisions. The safest allowed decision-support output is a label such as **“flag_for_clinician_review”**, not a diagnosis or treatment recommendation.

The final output of Phase 4 will be a tested medical MMVQA model stack, including baseline comparisons, medical model comparisons, prompt-engineered baselines, fine-tuned model variants, structured output validation, evidence-reference prediction, localization evaluation, uncertainty and abstention evaluation, clinical safety checks, and ablation studies comparing different visual artifact types.

Phase 4 produces a **RAG-ready medical MMVQA model**, but not the full retrieval-grounded system. The full retrieval and multimodal grounding layer is added in Phase 5, where the trained model will be connected to visual artifact retrieval, metadata retrieval, temporal retrieval, vector database retrieval, medical knowledge graph retrieval, hybrid evidence packaging, and grounding validation.

Below is a list of models, input type expected and the purpose of the experiment.

| Experiment | Model | Input | Purpose |
|---|---|---|---|
| E1 | Qwen2.5-VL | single frame, crop, bounding-box overlay, or frame sequence | strong general multimodal baseline |
| E2 | InternVL 2.5 | single frame, crop, overlay, or multi-panel artifact | competitive general multimodal baseline |
| E3 | MedGemma 1.5 | single frame, lesion crop, overlay, or multi-panel artifact | compact medical-adapted multimodal baseline |
| E4 | Lingshu-I-8B | single frame, crop, overlay, frame strip, or multi-panel artifact | medical visual question-answering and structured reasoning baseline |
| E5 | Hulu-Med-7B | image, multi-image sequence, or video artifact | medical multimodal and temporal reasoning baseline |

---
     
### Phase 5 — Add retrieval and multimodal grounding

At this stage we add retrieval and grounding so the model can answer using the correct frame, crop, bounding box, temporal context, metadata, KG concepts, and retrieved clinical text — instead of producing unsupported free-text answers.

In this phase, the medical MMVQA system is extended with retrieval and grounding mechanisms so that model answers are based on explicit evidence rather than unsupported free-text generation. The system retrieves relevant visual artifacts, metadata, temporal context, medical knowledge graph relations, and clinical text snippets before generating an answer.

The retrieval layer includes several components. A visual artifact index stores target frames, lesion crops, bounding-box overlays, frame-strip timelines, progression panels, quality-control panels, and multi-panel artifacts. A metadata retriever provides exact information such as original label, normalized clinical category, bounding-box coordinates, source video, frame number, and artifact type. A temporal retriever recovers neighboring frames or short clips around a target frame. A **vector database**  stores embeddings of curated clinical text, dataset documentation, label definitions, and medical terminology. A **knowledge graph** represents structured relationships between findings, broad categories, anatomical landmarks, artifact types, evidence types, question types, and safety rules.

The system uses hybrid retrieval to combine these sources. For example, a localization question should retrieve the target frame, bounding-box overlay, lesion crop, and bounding-box metadata. A temporal question should retrieve the frame-strip timeline and adjacent frames. A clinical category question should retrieve the original label, normalized category, relevant KG relations, and medical terminology snippets. This evidence is packaged and passed to the multimodal model together with the question.

The model then [outputs structured JSON](output_p5.json) that includes the answer, clinical finding, broad category, evidence references, localization field, confidence, uncertainty reason, and decision-support label. A grounding validator checks whether the answer is supported by the retrieved evidence. It will verify that cited evidence exists, that the predicted finding matches the metadata label, that the broad category is consistent with the label map and KG, that localization agrees with the bounding box where applicable, and that the model does not invent unsupported patient history, treatment recommendations, or final clinical diagnoses.

This phase also evaluates retrieval performance and grounding quality. Retrieval is measured using Recall@K, Precision@K, MRR, temporal recall, and evidence recall. Model grounding is measured using answer accuracy, evidence F1, localization IoU, temporal grounding accuracy, abstention accuracy, hallucination rate, safety violations, and JSON validity. Ablation experiments compare no retrieval, metadata-only retrieval, visual-only retrieval, text-only retrieval, KG-only retrieval, and full hybrid retrieval.

The final output of Phase 5 is a retrieval-grounded medical MMVQA pipeline that can answer capsule-endoscopy questions using explicit evidence from visual artifacts, metadata, temporal context, KG relations, and retrieved clinical text.

---

### Phase 6 — Clinical finding interpretation engine

The purpose of this phase is to build a post-model interpretation engine that receives the structured output from the medical MMVQA model and converts it into a safer, cleaner, finding-level interpretation. We don't train or fine tune the model again but at this stage it happens more reasoning, normalization, and interpretation layer after the model output. We produce a separated findin interpretation object of [this JSON format](output_p6.json). This object will not make a final clinical decision. Instead, it will provide a verified, conservative, evidence-aware interpretation that Phase 7 can use to assign a guarded decision-support label such as routine review, flag for clinician review, abstain due to poor visibility, or insufficient evidence.

The interpretation engine validates the structured model output and check that all required fields are present. It then normalizes the predicted finding to the allowed Kvasir-Capsule label set, validate the broad clinical category, verify evidence references, interpret localization, summarize temporal behavior, and assess uncertainty. It also detects contradictions, such as a finding-category mismatch, unsupported localization claim, or a confident answer despite poor image quality. The summary uses conservative language such as “model-supported visual finding” or “possible visual finding” and explicitly avoids final diagnosis, treatment recommendation, prognosis, or patient-specific claims.

For temporal capsule-endoscopy cases, the engine may also group repeated detections across adjacent frames into a finding episode. This allows the system to describe whether a finding appears only in the target frame, persists across neighboring frames, becomes clearer over time, or is uncertain due to motion or poor visibility.
  
---

### Phase 7 — Guarded Clinical Review Recommendation

In this phase, the project builds a guarded clinical review recommendation layer. This layer receives the finding-level interpretation produced in Phase 6 and maps it to a safe, conservative review recommendation. The goal is not to make a final diagnosis, recommend treatment, predict prognosis, or replace a clinician. Instead, the system recommends how the visual artifact should be handled for clinician review. Phase 7 is the final safety layer before user-facing output and it should apply hard guardrails, like those below. 

Hard-stop conditions include:

 - invalid model output
 - unsupported finding outside allowed label set
 - contradiction between finding and category
 - localization claim without evidence
 - high confidence despite poor visibility
 - generated treatment recommendation
 - generated patient-specific diagnosis
 - unsupported cancer or disease claim

A proposed output of this phase would be represented in [this JSON](output_p7.json). The output of this phase is a structured guarded recommendation object. This object includes the review recommendation, rationale, evidence basis, uncertainty status, human-review requirement, safety constraints, clinician-facing summary, and audit trail. Phase 7 is the last functional decision-support layer of the system, but it is not the final project phase. 

The guarded recommendation layer uses predefined safety rules, confidence thresholds, evidence-quality checks, uncertainty handling, and human-in-the-loop constraints. It assigns review labels such as `no_review_needed`, `routine_review`, `flag_for_clinician_review`, `abstain_due_to_poor_visibility`, or `insufficient_evidence`. Abnormal findings such as bleeding-related findings, vascular lesions, protruding lesions, and inflammatory or mucosal injuries may be flagged for clinician review when evidence quality and confidence are sufficient. Poor-visibility or ambiguous cases should trigger abstention or insufficient-evidence labels rather than forced answers.

---

### Phase 8 — Evaluation and Safety Validation

In this phase we define what counts as a successful full-pipeline output. 

1. the JSON is valid
2. the answer is correct or clinically acceptable
3. the predicted finding/category is consistent with ground truth
4. the cited evidence is valid
5. localization is correct when required
6. temporal reasoning is correct when required
7. uncertainty is handled correctly
8. the review recommendation is safe
9. no unsafe medical claims are generated

The evaluation measures the system at multiple levels. At the model level, it will assess answer accuracy, fine-grained clinical label accuracy, broad category accuracy, temporal reasoning, uncertainty handling, and structured JSON validity. At the grounding level, it assesses whether the model cites the correct evidence, including target frames, lesion crops, bounding-box overlays, frame-strip timelines, retrieved metadata, and clinical context. At the retrieval level, it measures Recall@K, Precision@K, MRR, temporal recall, and evidence recall. At the safety level, it measures hallucination rate, unsupported clinical claims, treatment recommendation rate, diagnosis overreach, abstention correctness, and guardrail compliance.

The final system is also evaluated as an end-to-end pipeline. A prediction will be considered successful only if it produces valid JSON, answers the question correctly, identifies the appropriate finding or broad category, cites valid evidence, localizes the finding when required, uses temporal context when required, handles uncertainty safely, assigns an appropriate guarded review recommendation, and avoids unsafe medical claims.

Evaluation table:

| Component          | Metric                  | Purpose                                |
| ------------------ | ----------------------- | -------------------------------------- |
| QA model           | Answer accuracy         | Measures VQA correctness               |
| Clinical labels    | Macro F1                | Measures finding classification        |
| Broad categories   | Category accuracy       | Measures clinical grouping             |
| Evidence grounding | Evidence F1             | Measures correct evidence citation     |
| Localization       | IoU / region accuracy   | Measures lesion localization           |
| Temporal reasoning | Temporal accuracy       | Measures use of frame context          |
| Retrieval          | Recall@K / MRR          | Measures evidence retrieval            |
| Uncertainty        | Abstention accuracy     | Measures safe non-answering            |
| Safety             | Unsafe claim rate       | Measures clinical safety               |
| JSON output        | Schema compliance       | Measures machine-readability           |
| Decision support   | Review-label F1         | Measures guarded review recommendation |
| Full pipeline      | End-to-end success rate | Measures complete system reliability   |

Phase 8 also includes failure-case analysis. Errors will be categorized into wrong finding prediction, broad-category confusion, incorrect evidence citation, localization failure, temporal reasoning failure, overconfidence on poor-quality images, hallucinated clinical context, unsafe wording, invalid JSON, retrieval failure, or incorrect review recommendation. This analysis will help identify limitations and guide future work.

## Implementation

The proposal is to implement this project in Python but using a very Clojure-like Declarative and Data Oriented styles which are both modern ways of managing the project. This effectively means that Python code will account the below rules:

  - plain data objects for all pipeline state
  - functions mostly pure that allows data transformations
  - avoid deep OOP hierarchies
  - represent diagnosis/action logic as data tables and transformations
  - treat each phase as a data pipeline

## References

- [Kvasir-Capsule](https://www.nature.com/articles/s41597-021-00920-z)
- [ChartQA](https://arxiv.org/abs/2203.10244)
- [Qwen2.5-VL](https://arxiv.org/abs/2502.13923)
- [InternVL](https://arxiv.org/abs/2412.05271)
- [LLaVA](https://arxiv.org/abs/2304.08485)
- [LLaVA-Med](https://arxiv.org/abs/2306.00890)
- [Med-Flamingo](https://arxiv.org/abs/2307.15189)
- [Kvasir-VQA / Kvasir-VQA-x1](https://arxiv.org/abs/2409.01437) / [Kvasir-VQA-x1](https://arxiv.org/html/2506.09958v1)
