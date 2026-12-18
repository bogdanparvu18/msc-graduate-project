# Executive report: Phase 2, Sector 8 — Visual input preparation with verified archive delivery

**Sources** · [S8 notebook](../../../notebooks/phase2/phase2_08_visual_input_preparation.ipynb) · [Saved execution](https://github.com/bogdanparvu18/msc-graduate-project/blob/aa5f49383ae257ddf635d67e91c2a2986fd93dd8/notebooks/phase2/phase2_08_visual_input_preparation.ipynb) · [Metadata published 17 December 2026](https://github.com/bogdanparvu18/msc-graduate-project/commit/4cbfefd4c2935fe7b92f11fd619a95fd173551fc)

**Full run** · [Summary](metadata/d134aa80f0b57bc7703f84e5bf6a05b943bfdc2c27ccd7b2c616c3b664e29dc6/reports/summary.json) · [Configuration](metadata/d134aa80f0b57bc7703f84e5bf6a05b943bfdc2c27ccd7b2c616c3b664e29dc6/configs/sector8_config.json) · [S7 snapshot](metadata/d134aa80f0b57bc7703f84e5bf6a05b943bfdc2c27ccd7b2c616c3b664e29dc6/configs/upstream_snapshot.json) · [Storage index](configs/sector8_github_storage.json) · [Delivery report](reports/sector8_archive_delivery.json)

## Executive summary

Sector 8 prepares visual evidence for the MMVQA benchmark. The full run (`max_subjects=None`) retained **66,127 original image references** and generated **153,436 JPEGs** across ten product types. The resulting **219,563 visual records** support **251,385 model-input recipes** across 13 variants. Each of the 47,239 subjects represents an annotation and its source image. Several recipes can reuse a single JPEG.

The new `temporal_window` product selects frames independently of a designated target, so a finding can appear at different positions in the sequence. The companion `temporal_numbered` product gives the original selections and previously uncovered frames visible local numbers. Together they cover **66,118 of 66,118 eligible physical frames**, including **855** that previously lacked visible numbers. Multiple file paths can refer to the same physical frame.

Compared with the [previous export](https://github.com/bogdanparvu18/msc-graduate-project/blob/e4ba001c30c81dbc1f6ffd5ec5949de9f93b43f6/outputs/phase2/sector8/metadata/5d2f2d49883814ea4c8226b409c6139a125b95bd02cf3bbe29bcb5f83f80c865/reports/summary.json), the two products add **35,235 JPEGs** and **34,577 recipes**. Counts for all eight existing products and eleven existing input variants are unchanged. The difference is 658 windows without an annotated subject.

**Preparation is complete.** Every recipe has available pixels. Phase 3 still needs to establish question eligibility, validate answers against the displayed evidence and assign final splits. S8 records `training_ready=false`.

### Why add a new temporal product?

The original `temporal_collage` shows the context around a known S7 target. Its captions include source frame indices, time offsets and a `target` marker. If a localization question asks for that same frame, a model can read the marker without recognizing the finding. Removing the marker alone leaves another shortcut. In **all 21,936 five-frame baseline collages** in this export, the S7 target occupies the middle position. This is why S8 changes both the captions and the way it selects frames.

| Variant | How S8 chooses frames | What S8 prints on the image | Intended use |
| --- | --- | --- | --- |
| `temporal_collage` | Select the S7 target and its nearest available observations by absolute time offset. | Source indices, offsets and target marker | Retain the original target-centred comparison. |
| `temporal_numbered` | Reuse those selections, with separate recovery views for uncovered remainders. | `Frame 1` through `Frame N` | Compare caption changes on matched selections and extend numbering coverage. |
| `temporal_window` | Group five eligible frames from one video before consulting annotations. | `Frame 1` through `Frame 5` | Study localization without a designated target slot. |

**How a window is built**

1. Group eligible physical frames by `video_key`. Treat matching file aliases as one observation. Starting at the first unused index `s`, take available indices through `s + 120` inclusive. The span bounds the index difference. Gaps in the available frames are allowed.
2. Within each block, rank each index by the 8-byte BLAKE2b digest of the UTF-8 string `window:v1:{video_key}:{frame_index}`, breaking ties by frame index. Take disjoint groups of five in hash order. Labels, previous panels, historical splits and future questions have no role in this ranking. The available frames still come from the S7 inventory, so the procedure cannot recover frames outside that inventory.
3. Sort each complete group chronologically and assign local numbers starting at 1. If the group contains an eligible annotation, link the window to the lowest eligible subject ID after grouping. The model sees neither this association nor a target marker. The manifest preserves the original video, frame indices, source hashes and gaps.
4. Record any incomplete group separately. Keep recovery views in `temporal_numbered` so that reusing neighbours never changes the disjoint five-frame groups.

**Two examples from the published manifests** show how this works in video `64440803f87b4843`. The columns are the visible captions. The values are private source indices. Bold marks the frame annotated with lymphangiectasia for this report only.

| Window ID prefix | Frame 1 | Frame 2 | Frame 3 | Frame 4 | Frame 5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `462c4bab` | 13703 | 13722 | 13724 | **13749** | 13766 |
| `09e4beca` | **21827** | 21841 | 21849 | 21857 | 21887 |

The same finding has a verified annotation at Frame 4 in one window and Frame 1 in the other. The other four frames in each example are unlabelled. Their clinical status remains unknown.

**Position check.** Restrict each variant to five-frame images with exactly one frame carrying a verified label. Join `visual_manifest` to `visual_source_manifest` by `artifact_id`, then collect `verified_labels_json` from `source_evidence_manifest` by `physical_frame_id`, combining aliases. Count each image once by the chronological position of its labelled frame.

| Five-frame images with one labelled frame | Frame 1 | Frame 2 | Frame 3 | Frame 4 | Frame 5 | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `temporal_collage` | 0 | 0 | 1,071 | 0 | 0 | 1,071 |
| `temporal_window` | 296 | 59 | 111 | 123 | 280 | 869 |

The fixed middle position disappears in this subset, but the distribution remains uneven. The two rows cover different sets of images. These counts describe annotation placement only. Any claim about answer bias or model accuracy requires a separate evaluation on validated questions.

**Temporal scope.** In 12,884 of 12,890 windows, adjacent source indices have unequal gaps. The largest adjacent difference is 107 indices. Local numbers establish order among the displayed observations. They cannot establish elapsed time, continuity, lesion onset or duration.

## Workflow

| Stage | What the notebook does |
| --- | --- |
| Resolve S7 | Find the latest change to `configs/sector7_state.json` on `main` once, then read the catalog and nine dependencies at that commit. This run resolved [`ef44f48`](https://github.com/bogdanparvu18/msc-graduate-project/commit/ef44f481ea6ed653246adae876e043df04fd0dca). Check file sizes and SHA-256 values on SSD. For replay, use the recorded commit and catalog hash together. |
| Stage sources | Use the native Drive mount in Colab or the Drive API and an SSD cache in Jupyter. Check cached bytes against S7 before downloading missing or mismatched files. Preserve originals by reference. |
| Plan products | Record ordered sources, construction parameters, annotation assistance and skipped requests. The run signature covers upstream inputs, implementation, semantic settings, rendered identities, sources, subjects and their variants, skipped decisions and the plan summary. |
| Render and resume | Check rendering identity, local frame mappings, file size and SHA-256. Reuse verified SSD products, try compatible archived or legacy products, and render remaining work in bounded batches. |
| Build recipes | Separate ordered image inputs from annotation evidence. Compute shared-source groups after planning all views, including unlabelled windows. Write seven Parquet tables, their schemas, compressed JSONL recipes and recovery metadata. |
| Deliver and publish | Pack one TAR per product type. Verify Drive sizes and SHA-256 values, fetch and hash the metadata, recheck Drive, then publish metadata and verify the committed GitHub content. |

## Results visible in the saved notebook

The saved execution in Sections 8–12 and the published manifests describe the full run, despite an older note in Section 4 about pending generation. The RunPod execution used Jupyter, Python 3.11.10 and an NVIDIA A40. GPU-only probes failed and the permitted `HYBRID_CPU_GPU` nvJPEG backend passed preflight. Section 9 ran **577 batches** and verified **153,436 of 153,436 planned JPEGs**. It generated all of them from source, with zero reused and zero restored. The run allowed up to 1,000 unique sources per batch and requested `batch_workers=50` and `render_workers=96`. Actual concurrency depends on available memory.

| Measure | Full run |
| --- | ---: |
| Source file paths / eligible physical frames | 66,127 / 66,118 |
| Annotation-based subjects | 47,239 |
| Original references + derived JPEGs | 66,127 + 153,436 |
| Visual records / ordered source links | 219,563 / 654,441 |
| Recipes with available pixels / total | 251,385 / 251,385 |
| Subjects eligible for the six-variant comparison | 2,183 |
| Shared-source groups | 232 |
| Skipped product requests | 81,272 |
| Final splits / QA status | Pending / not authored |

### Temporal coverage and recovery

- **12,890 complete windows** contain 64,450 distinct physical frames. Of these windows, 12,232 have an annotation-based recipe. The other 658 remain in the visual and source manifests for context. They have no entry in `benchmark_input_manifest` or `model_inputs.jsonl.gz`. An unlabelled window cannot serve as a verified negative.
- **797 incomplete groups** account for the remaining 1,668 physical frames. In 672 groups, all remaining frames already appeared in the original numbered selections. The other 125 groups received a recovery view using up to five frames from the end of the same block's hash ranking. Recovery may reuse neighbouring frames. Only previously uncovered remainder frames can supply its recipe owner.
- **22,345 numbered views** comprise 22,220 re-rendered S7 selections and 125 recovery views. Use `source_temporal_collage_id` in `visual_manifest.params_json` to identify the matched selections when comparing captions. Across both new variants, local numbering reaches all 66,118 eligible physical frames. For example, the complete windows include 821 of 854 verified ulcer frames, while the union includes all 854.

The 81,272 skipped requests comprise 43,112 annotations without a usable box, 23,075 combined panels without additional evidence, 13,378 segments with fewer than two verified anchors, 910 comparisons without a verified same-video normal reference and 797 incomplete windows. A remainder stays in this audit even when a separate numbered view supplies coverage.

### What the model receives

`s8_load_model_input` returns `question`, `images` and `image_roles`. It keeps source paths, annotation labels and answer evidence out of those fields. The Section 10 `fullcrop` preview loads a 336 × 336 original and a 110 × 116 crop, in that order.

| Input variant | Images per recipe | Recipes |
| --- | --- | ---: |
| `full` | One original frame | 47,239 |
| `crop` | One region crop | 4,127 |
| `fullcrop` | Original followed by crop | 4,127 |
| `fullcrop_panel` | One paired full-frame and crop image | 4,127 |
| `overlay` | One full frame with annotated boxes | 4,127 |
| `temporal_multi` | Separate chronological source frames | 22,220 |
| `temporal_collage` | One target-centred collage | 22,220 |
| `temporal_numbered` | One locally numbered selection or recovery view | 22,345 |
| `temporal_window` | One locally numbered five-frame window with a subject | 12,232 |
| `progression` | One panel of observed segment anchors | 33,861 |
| `qc` | One target and neighbour quality panel | 47,239 |
| `comparison` | One target and verified normal reference panel | 3,357 |
| `combined` | One panel combining available evidence | 24,164 |
| **Total** | **13 variants** | **251,385** |

The `same_cohort_eligible` flag still checks availability of `full`, `crop`, `fullcrop`, `overlay`, `temporal_multi` and `temporal_collage` for the same subject. The two new variants leave this comparison unchanged. Question equivalence requires separate validation. Crops and boxes use upstream annotations and must retain their `annotation_assisted` status in comparisons.

## Outputs and scope

Section 9 wrote the run under `/workspace/mmvqa_sector8_v2/runs/<processing_signature>`. The default Colab workspace remains `/content/mmvqa_sector8_v2`. The export uses `MMVQA_Clinical/outputs/phase2/sector8` in Drive. Each archive preserves member paths under `products/<kind>/`. Rendering used JPEG quality 95 and 336-pixel panel image areas.

| Product folder | JPEGs | Construction |
| --- | ---: | --- |
| `roi_crop` | 4,127 | Expand the annotated box by 20% on each side and clip to image boundaries. |
| `bbox_overlay` | 4,126 | Draw available annotation rectangles on a copy of the original. |
| `evidence_panel` | 4,127 | Pair the full frame with its crop. |
| `temporal_collage` | 22,220 | Show up to five frames around the S7 target with the original captions. |
| `temporal_numbered` | 22,345 | Give original selections and recovery views local chronological numbers. |
| `temporal_window` | 12,890 | Display five full frames selected by deterministic hash within one video. |
| `progression_panel` | 8,842 | Show two to five distinct verified anchors from the same segment. |
| `quality_panel` | 47,238 | Pair the target with up to two neighbours within 30 frame indices using blur, contrast and brightness metrics. |
| `comparison_panel` | 3,357 | Pair the target with a distinct, explicitly normal same-video reference in deterministic order. |
| `combined_panel` | 24,164 | Combine a full frame with available local or temporal evidence. |
| **Total** | **153,436** | **10 product types** |

Product sharing explains why 8,842 progression panels support 33,861 recipes. These panels show observed anchors only. They cannot establish clinical progression. Quality metrics remain uncalibrated, and the comparison pairs have no independent clinical matching assessment.

### Manifests and split constraints

The active processing signature is `d134aa80f0b57bc7703f84e5bf6a05b943bfdc2c27ccd7b2c616c3b664e29dc6`. The paths below are logical paths under `metadata/<processing_signature>/`. Follow the [storage index](configs/sector8_github_storage.json) to retrieve each file directly or reconstruct it from parts.

| Logical artifact | Contents |
| --- | --- |
| `results/source_evidence_manifest.parquet` | 66,127 paths with source identities, hashes, verified labels, annotation links and QC. |
| `results/visual_manifest.parquet` | 219,563 views with image dimensions, product parameters, source references and hashes. |
| `results/visual_source_manifest.parquet` | 654,441 ordered links from visual artifacts to original frames, including local numbers and group IDs. |
| `results/skipped_products.parquet` | 81,272 decisions with reasons, scope and available evidence. |
| `results/benchmark_input_manifest.parquet` | 251,385 ordered recipes with availability, annotation assistance, cohort and split information. |
| `results/benchmark_ground_truth_manifest.parquet` | 47,239 annotation records. Question and answer fields remain empty. |
| `results/shared_source_groups.parquet` | 232 connected components with their physical frames, source hashes, video keys and historical splits. |
| `results/*_schema.json` | Column names, dtypes and row counts for the seven tables. |
| `benchmark/model_inputs.jsonl.gz` | Ordered input recipes for the loader. |
| `configs/artifact_records.json.gz` | Recovery records for validating completed products. |
| `configs/sector8_config.json`, `configs/upstream_snapshot.json`, `reports/summary.json` | Run configuration, consumed S7 revision and hashes, coverage and completion status. |

For a local frame, look up `artifact_id` and `local_frame_id` in `visual_source_manifest` to recover `video_key`, `frame_index`, `physical_frame_id`, `source_sha256` and `shared_source_group_id`. The readable `shared_source_group_name` lists original indices per video, including gaps.

S8 connects sources that share a physical frame or SHA-256, appear together in a product, or participate in the same input recipe. New windows can join previously separate components, so S8 computes groups **after** planning all products. The count changed from 237 to 232. For frame-disjoint evaluation, keep each complete group in one split. For video-disjoint evaluation, also keep together groups that share any video in `source_video_keys_json`, including transitive links. Historical `upstream_splits` remain provenance.

### Archive delivery and GitHub publication

| Destination | Verified contents |
| --- | --- |
| Google Drive | 10 TAR archives containing 153,436 JPEGs (15,418,726,400 archive bytes) plus 22 metadata files. The saved receipt confirms **32 of 32** objects with zero pending. |
| GitHub | 22 logical metadata files fetched from Drive plus the verification report. Of these 23 files, 15 are direct and 8 use 31 binary parts. With the storage index, this gives **47 physical bundle files**, excluding this README. |

The logical catalog `configs/sector8_state.json` records output hashes. `configs/sector8_archives.json` lists each TAR and its image members. `configs/sector8_archive_state.json` links those archives to the run. The [delivery report](reports/sector8_archive_delivery.json) records the local and Drive SHA-256 values at publication time. The image archives stay in Drive.

Section 12 published all 47 files in [`4cbfefd`](https://github.com/bogdanparvu18/msc-graduate-project/commit/4cbfefd4c2935fe7b92f11fd619a95fd173551fc), using 45 uploaded and two reused Git objects. To reproduce the export, read the index and files at one revision. Verify each `metadata/_github_chunks/<sha256>.bin` part against its indexed size and hash, assemble in offset order and verify the full file's size and SHA-256 before use. The [saved execution](https://github.com/bogdanparvu18/msc-graduate-project/commit/aa5f49383ae257ddf635d67e91c2a2986fd93dd8) records the publication checks. The receipt describes Drive at export time.
