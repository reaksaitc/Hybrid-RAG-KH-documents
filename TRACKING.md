# Hybrid RAG for Khmer Documents
## Project Progress Tracker

Last updated: 2027-01-01
Branch: reaksa
Project Leader: DIN Reaksa
Current checkpoint: PCC-01
Current implementation: R03
Next deployment task: Phase 09.5
Next research task: Phase 10

## 1. Status Definitions

- COMPLETED: Implementation and required verification completed.
- PASS: Specified test or acceptance criterion passed.
- IN PROGRESS: Work currently being performed.
- PENDING: Work has not started.
- BLOCKED: Cannot proceed until a dependency is resolved.
- CONDITIONAL: Requires supporting experimental evidence.
- UNVERIFIED: Implementation exists but has not been validated.
- SUPERSEDED: Preserved historical work replaced by later work.

A successful syntax check does not imply runtime correctness.
A smoke test does not imply general system accuracy.
Historical benchmark results do not automatically apply
to modified implementations.

## 2. Current Project Snapshot

| Component | Current state |
|---|---|
| Working branch | reaksa |
| Repository | Hybrid-RAG-KH-documents |
| Official documents | 3 |
| Processed PDF pages | 377 |
| Indexed pages | 321 |
| Indexed passages | 3221 |
| Default configuration | R01 |
| Enhanced configuration | R03 |
| Embedding model | BGE-M3 |
| Semantic reranker | BAAI/bge-reranker-v2-m3 |
| Generator | Qwen2.5:3B |
| Reranker execution | Isolated CPU subprocess |
| Candidate budget | 10 |
| Evidence budget | 3 |
| Native CLI | Smoke tested |
| Native Streamlit | Smoke tested |
| Enhanced Docker build | PASS |
| Enhanced Docker runtime | PENDING |
| Final research configuration | Not yet selected |

## 3. Stage A - Functional System

### Phase 01 - Document Acquisition

- [x] Register three official education policy documents.
- [x] Implement document downloading.
- [x] Check PDF readability.
- [x] Generate document hashes and manifest.
- [x] Acquire all 377 PDF pages.
- [ ] Independently verify extracted benchmark evidence.

Status: COMPLETED for acquisition.

### Phase 02 - OCR and Quality Assessment

- [x] Configure Tesseract Khmer OCR.
- [x] Compare OCR segmentation settings.
- [x] Process all 377 pages.
- [x] Record OCR confidence and quality flags.
- [x] Identify candidate, review and excluded pages.
- [ ] Manually verify all source extractions.
- [ ] Validate numerical tables and budget units.

Status: COMPLETED for baseline implementation.
Source accuracy remains partially unverified.

### Phase 03 - Chunking and Indexing

- [x] Implement structural page-aware chunking.
- [x] Preserve document and page metadata.
- [x] Generate 3221 indexed passages.
- [x] Preserve source URLs and passage identifiers.
- [x] Identify short passages.
- [ ] Evaluate improved chunk boundaries.
- [ ] Evaluate parent-child retrieval.

Status: COMPLETED for baseline implementation.

### Phase 04 - Hybrid Retrieval

- [x] Implement character-trigram lexical retrieval.
- [x] Implement BGE-M3 dense retrieval.
- [x] Implement hybrid score fusion.
- [x] Implement embedding caching.
- [x] Implement section-aware ranking.
- [x] Implement page diversification.
- [x] Evaluate retrieval candidate budgets.

Status: COMPLETED.

### Phase 05 - Baseline RAG

- [x] Integrate Qwen2.5:3B.
- [x] Implement evidence-grounded prompting.
- [x] Implement source citations.
- [x] Implement numerical validation.
- [x] Implement unsupported-question abstention.
- [x] Implement answer verification.
- [x] Implement bounded inference recovery.
- [x] Build baseline Streamlit application.
- [x] Verify baseline Docker deployment.
- [x] Preserve midterm-baseline-v1 checkpoint.

Status: COMPLETED for baseline milestone.

### Phase 06 - Semantic Reranking Research

- [x] Diagnose evidence selection failures.
- [x] Compare evidence budgets K=3, K=5 and K=8.
- [x] Evaluate BGE Reranker V2 M3.
- [x] Prepare 30 answerable question candidate sets.
- [x] Evaluate 300 answerable question-passage pairs.
- [x] Evaluate 100 unsupported question-passage pairs.
- [x] Save precomputed reranked evidence.
- [x] Evaluate R02 end-to-end performance.

Historical retrieval results:

- Hit@1: 40% to 60%.
- Hit@3: 70% to 83.33%.
- MRR@10: 0.5883 to 0.7312.
- Candidate page Hit@10: 29/30.

Status: COMPLETED for development experiments.

### Phase 07 - Numerical Grounding Research

- [x] Diagnose incorrect numerical associations.
- [x] Implement question intent detection.
- [x] Implement attribute-aware percentage validation.
- [x] Test missing values and reversed associations.
- [x] Test wrong-year and negative evidence.
- [x] Pass 18 numerical grounding unit tests.
- [x] Integrate enhanced answer generation.
- [x] Evaluate R03 on 40 development questions.
- [x] Recover interrupted evaluation report.
- [x] Add separate checkpoint report writing.
- [x] Add atomic final report replacement.
- [x] Verify all 40 evaluation records.
- [x] Compare R02 and R03 changed answers.
- [x] Recommend R03 as enhanced research configuration.

Status: COMPLETED for historical experiments.

Limitations:

- Grounding supports limited numerical attributes.
- Numerical reference match remains 2/13.
- Evaluation references are not fully source verified.
- Results precede the later retry-control correction.

### Phase 08 - Native Deployment Integration

- [x] Inspect existing pipeline and application.
- [x] Implement semantic_worker.py.
- [x] Implement semantic_rerank.py.
- [x] Diagnose subprocess encoding errors.
- [x] Enable Python UTF-8 mode.
- [x] Verify semantic worker runtime.
- [x] Verify subprocess controller runtime.
- [x] Connect R03 to pipeline.py.
- [x] Preserve R01 as default.
- [x] Correct generation retry-control indentation.
- [x] Pass 18 existing regression tests.
- [x] Verify live R03 CLI.
- [x] Integrate Streamlit configuration selector.
- [x] Verify R01 browser execution.
- [x] Verify R03 browser execution.
- [ ] Directly test corrected generation retry behavior.
- [ ] Measure peak end-to-end memory consumption.
- [ ] Verify concurrent-request safety.

Live demonstration:

Question: PISA-D reading and mathematics percentages.

Expected values from retrieved source text:
- Reading: 8%.
- Mathematics: 10%.

R01 browser result:
- Abstained.
- Response time: 18.0 seconds.
- Citations: 0.

R03 browser result:
- Returned both requested percentages.
- Response time: 41.2 seconds.
- Citations: 1.
- Source: Teacher Policy Action Plan, PDF page 8.

Status: PASS for targeted native smoke tests.

These are single-question observations, not benchmark
averages or proof of general answer correctness.

### Phase 09 - Docker Integration

| Task | Description | Status |
|---|---|---|
| 09.1 | Resource and dependency inspection | PASS |
| 09.2 | Enhanced Dockerfile preparation | PASS |
| 09.3 | Compose override validation | PASS |
| 09.4 | Enhanced Docker image build | PASS |
| 09.5 | Enhanced Docker runtime verification | PENDING |
| 09.6 | Stable R03 checkpoint | PENDING |

Build evidence:

- Enhanced Docker build completed successfully.
- Build steps: 17/17.
- Build duration: 235.1 seconds.
- Image: hybrid-rag-kh-documents-rag-app:latest.
- CPU-only PyTorch installation succeeded.
- Enhanced Python dependencies installed.
- Existing model cache configured through bind mount.

Important:

The enhanced image uses the same generated image name
as the default Compose application image.

Separate image names should be considered to prevent
lightweight and enhanced builds from replacing the same tag.

The original lightweight Dockerfile remains available.

Runtime acceptance criteria:

- Existing Ollama model volume remains available.
- Processed knowledge base is accessible.
- Reranker cache can be loaded inside Linux.
- R03 executes without downloading model weights.
- Correct Khmer answer and citations are returned.
- No unexpected subprocess remains active.
- R01 remains usable.

## 4. Stage B - Research and Optimization

### Phase 10 - Source and Benchmark Verification

Status: PENDING.

- [ ] Locate original PDF evidence for every question.
- [ ] Verify reference answers.
- [ ] Verify numerical units.
- [ ] Review ambiguous question Q013.
- [ ] Review table and budget questions.
- [ ] Review unsupported-question classifications.
- [ ] Record benchmark corrections.
- [ ] Freeze verified development benchmark.

### Phase 11 - Oracle Evidence Evaluation

Status: PENDING.

- [ ] Establish corrected implementation baseline.
- [ ] Select controlled diagnostic questions.
- [ ] Prepare raw OCR evidence.
- [ ] Prepare manually verified evidence.
- [ ] Compare normal retrieval and oracle evidence.
- [ ] Measure generation before verification.
- [ ] Measure generation after verification.
- [ ] Classify remaining failure causes.
- [ ] Select evidence-supported improvement priorities.

### Phase 12 - Document Understanding

Status: CONDITIONAL.

- [ ] Investigate layout-aware OCR.
- [ ] Investigate table-aware extraction.
- [ ] Preserve headings and numerical units.
- [ ] Evaluate extraction quality improvements.

### Phase 13 - Adaptive Context Construction

Status: CONDITIONAL.

- [ ] Evaluate neighboring passage expansion.
- [ ] Evaluate parent-child retrieval.
- [ ] Evaluate section-aware context reconstruction.
- [ ] Compare adaptive evidence budgets.

### Phase 14 - Generalized Numerical Grounding

Status: CONDITIONAL.

- [ ] Define structured numerical fact schema.
- [ ] Preserve indicator and population.
- [ ] Preserve year and assessment.
- [ ] Preserve numerical value and unit.
- [ ] Preserve document and page provenance.
- [ ] Avoid benchmark-specific answer rules.
- [ ] Evaluate on different numerical question types.

### Phase 15 - Generator Comparison

Status: CONDITIONAL.

- [ ] Establish controlled comparison protocol.
- [ ] Obtain approval for external API use if needed.
- [ ] Compare models using equivalent evidence.
- [ ] Measure answer correctness and latency.
- [ ] Decide whether generator replacement is justified.

### Phase 16 - R04 Comparative Evaluation

Status: PENDING.

- [ ] Integrate only experimentally supported changes.
- [ ] Evaluate R04 against preserved configurations.
- [ ] Compare answer correctness.
- [ ] Compare evidence retrieval.
- [ ] Compare citation correctness.
- [ ] Compare numerical accuracy.
- [ ] Compare abstention.
- [ ] Compare latency and memory requirements.
- [ ] Recommend final configuration.

## 5. Stage C - Final Academic Outcome

### Phase 17 - Independent Held-Out Evaluation

Status: PENDING.

- [ ] Construct genuinely unseen questions.
- [ ] Verify original PDF references.
- [ ] Freeze the evaluation dataset.
- [ ] Prevent development and test leakage.
- [ ] Evaluate final configuration.
- [ ] Document final limitations.

### Phase 18 - Final Deployment and Documentation

Status: PENDING.

- [ ] Verify selected final deployment.
- [ ] Update public README.
- [ ] Complete research report.
- [ ] Prepare presentation.
- [ ] Prepare professor Q&A.
- [ ] Publish final Git checkpoint.

## 6. Active Risks and Blockers

| ID | Risk or limitation | Status |
|---|---|---|
| RISK-01 | Original source accuracy not fully verified | OPEN |
| RISK-02 | Numerical reference match only 15.38% | OPEN |
| RISK-03 | Benchmark ambiguity and reference quality | OPEN |
| RISK-04 | No fresh independent held-out benchmark | OPEN |
| RISK-05 | OCR and table extraction errors | OPEN |
| RISK-06 | High CPU inference latency | OPEN |
| RISK-07 | Limited laptop RAM | OPEN |
| RISK-08 | Concurrent-request safety unverified | OPEN |
| RISK-09 | Enhanced Docker runtime unverified | OPEN |
| RISK-10 | Historical metrics precede retry correction | OPEN |
| RISK-11 | Lightweight and enhanced image tag overlap | OPEN |
| RISK-12 | Fresh installation reproducibility unverified | OPEN |

## 7. Project Continuity Checkpoint

- [x] PCC-01.1 - Create PLAN.md.
- [x] PCC-01.2 - Create TRACKING.md.
- [x] PCC-01.3 - Create RESEARCH.md.
- [x] PCC-01.4 - Create DECISIONS.md.
- [x] PCC-01.5 - Create HANDOFF.md.
- [ ] PCC-01.6 - Verify enhanced Docker runtime.
- [ ] PCC-01.7 - Commit and push stable checkpoint.
- [ ] PCC-01.8 - Transition to new conversation.

## 8. Next Executable Task

PCC-01.6 - Verify enhanced Docker runtime.

Do not start R04 implementation before:

1. Completing continuity documentation.
2. Preserving the existing R03 checkpoint.
3. Verifying benchmark source evidence.
4. Conducting oracle evidence evaluation.

## 9. Progress Maintenance Rules

After every major task:

- Record the exact verification result.
- Record errors and unresolved limitations.
- Update the current task.
- Update HANDOFF.md at major checkpoints.
- Preserve historical experimental results.
- Do not overwrite previously accepted evidence.
- Obtain Project Leader approval for major changes.

## 10. Latest Docker Diagnostic Progress

- [x] Phase 09.5a - Docker service startup.
- [x] Phase 09.5b - Linux inference execution.
- [x] Phase 09.5c - Oracle evidence diagnostic.
- [x] Phase 09.5d - Internal generation inspection.
- [x] Phase 09.5e - Context and validation checks.
- [x] Phase 09.5f - Raw generation trace.
- [ ] Targeted Docker answer-correctness acceptance.
- [ ] Stable R03 Git checkpoint.

Status: PARTIAL PASS.

Infrastructure works, but numerical generation failed
the targeted answer-correctness test.

Observed failure causes:
- Unsupported additional numerical value.
- Incomplete multiple-value answer.

The current research checkpoint must retain these
limitations explicitly.

## R03 Checkpoint Publication

- [x] R03 research checkpoint committed.
- [x] Remote reaksa branch synchronized.
- [x] Annotated tag r03-research-v1 published.
- [x] Aggregate evaluation metrics preserved.
- [x] Raw evaluation reports excluded from Git.

Checkpoint commit: 62ef697
Checkpoint tag: r03-research-v1

PCC-01 status: COMPLETED.

Next active research task:
Phase 10.1 - Original source and benchmark verification.

R03 answer-correctness acceptance remains unresolved.

## Phase 10 - Source and Benchmark Verification

- [x] Benchmark inventory inspection.
- [x] Source verification protocol.
- [x] Teacher Policy reference review.
- [x] Inclusive Education reference review.
- [x] Education Strategic Plan preliminary review.
- [x] Unsupported question inventory.
- [x] Corpus-wide lexical screening.
- [x] Development benchmark V2 creation.
- [x] Structural validation.
- [x] Development benchmark freeze.

Phase 10 status: COMPLETED WITH DOCUMENTED LIMITATIONS.

Next: Phase 11 - Controlled oracle evidence evaluation.

## Phase 11 Continuity Checkpoint - PCC-02

Recorded: 2027-01-01T17:46:06.200286+00:00
Base commit: 91a20b36e52f07af6fcb68a39a9dc93f258be86e

This section supersedes older progress and next-task entries.

Checkpoint base commit: 91a20b36e52f07af6fcb68a39a9dc93f258be86e
Branch: reaksa

| Task | Status |
|---|---|
| Phase 10 benchmark V2 | COMPLETE |
| Phase 11 inventory | COMPLETE |
| Phase 11 protocol | COMPLETE |
| P11-D01 generation diagnostics | COMPLETE |
| E02 raw OCR oracle dataset | COMPLETE |
| E03 source-corrected oracle dataset | COMPLETE |
| Oracle evidence freeze | COMPLETE |
| P11-D02 unit-aware evaluator | LOCAL TESTS PASS |
| P11-D03 experimental runner | PENDING |
| Integration testing | PENDING |
| Pilot experiment | PENDING |
| Full experiment | PENDING |
| Research analysis | PENDING |

### Implementation verification

P11-D01:
- Commit bb02c7b, published.
- 20 new tests and 18 existing tests passed.
- 1920 mocked compatibility comparisons reported by Codex.
- No live experimental validation yet.

Oracle evidence:
- Starting checkpoint for P11-D02: cbf6db9c.
- E02: 30 questions, 20 unique passages, 32 assignments.
- E03: 30 questions, 18 unique passages, 30 assignments.
- Both datasets frozen.

P11-D02:
- 43 new tests.
- 81 total tests passed locally in 0.081 seconds.
- Two new files, 690 lines reported.
- Committed locally; remote publication must be verified.

Next action: Verify remote synchronization, then prepare P11-D03.

Documentation checkpoint PCC-02 prepared.

## Phase 11 Research Completion Checkpoint - PCC-03

Date: 2027-01-02
Branch: reaksa
Implementation baseline: a287a79
Project Leader: DIN Reaksa
Status: Research assessment approved; checkpoint publication pending.

### Approved semantic results

| Configuration | Correct | Partial | Wrong | Abstained | Error | Strict | Weighted |
|---|---:|---:|---:|---:|---:|---:|---:|
| E01 | 8 | 4 | 7 | 11 | 0 | 26.67% | 33.33% |
| E02 | 13 | 2 | 0 | 15 | 0 | 43.33% | 46.67% |
| E03 | 13 | 2 | 0 | 15 | 0 | 43.33% | 46.67% |

E01: automatic hybrid retrieval and semantic reranking.
E02: manually selected raw OCR oracle evidence.
E03: manually corrected and reconstructed oracle evidence.

All configurations used the frozen development V2 benchmark
and the same generation and validation policies.

Full experiment: 90/90 completed, zero technical errors.
Scalar numerical correctness: E01 0/10, E02 1/10, E03 1/10.

These are development-set results, not independent test results.
Semantic grades were assigned by ChatGPT and approved by the
Project Leader. A second independent human review is unavailable.
E03 source corrections remain subject to source-level verification.

### Phase 11 implementation and verification

- P11-D01 generation diagnostics: completed, bb02c7b.
- Oracle evidence freeze: completed, cbf6db9.
- P11-D02 numerical evaluator: completed, 91a20b3.
- PCC-02 documentation: completed, 67745c3.
- P11-D03 controlled experiment runner: completed, bed2728.
- P11-F01 lifecycle repair: completed, a287a79.
- Regression verification: 139/139 passing tests.
- Smoke experiment: 3/3 records completed.
- Pilot-v1: 18/18 records, 3 technical errors.
- Pilot-v2: 18/18 records, zero technical errors.
- Full-v1: 90/90 records, zero technical errors.
- Semantic assessment: 90/90 records saved and approved.

Pending:
- Verify and publish PCC-03.
- Close Phase 11.
- Obtain Project Leader authorization for the next task.

No new production implementation has been authorized.


## Phase 12 Research Continuity Checkpoint - PCC-04

Date: 2027-01-02
Branch: reaksa
Implementation checkpoint: 7988dfe
Previous continuity checkpoint: PCC-03 (b992af6)

This checkpoint supersedes older pending-status instructions
where they conflict with the verified state below.
Historical research and decisions remain preserved.

Phase 11 is closed. Phase 12 is in progress.
Four of ten planned implementation tasks are published.
The integrated R04 configuration is not yet accepted.

### Implementation tracking

| Task | Status | Commit | Regression tests |
|---|---|---|---:|
| P12-01 | Completed | 2ca6801 | 165 |
| P12-08 | Completed | 17b1118 | 179 |
| P12-03 | Completed; accuracy regression documented | 68744ca | 201 |
| P12-04 | Completed | 7988dfe | 246 |
| P12-02 | Pending | - | - |
| P12-05 | Pending | - | - |
| P12-06 | Pending | - | - |
| P12-07 | Pending | - | - |
| P12-09 | Pending | - | - |
| P12-10 | Pending | - | - |

### Failure mechanism tracking

- F12-03: Document-period years absent from passage text
  cause otherwise useful monetary responses to fail standard
  numerical validation. Still relevant to LLM fallback.
- F12-04: Bare monetary amounts lack required units and fail
  the existing answer-language guard. Still relevant to fallback.
- F12-05: Inconsistent or incorrectly typed answerable flags.
  Strict Boolean parsing implemented; model compliance remains imperfect.
- F12-06: Duplicate JSON keys observed in Q025.
  Dedicated duplicate-key detection remains unresolved.
- F12-07: Multiline range/alternate values incorrectly
  accepted as scalar extraction candidates.
  Corrected in P12-04e and independently verified in P12-04f
  within the five-case probe and regression scope.

### P12-04 acceptance evidence

- Original implementation: 234 passing tests.
- Independent ambiguity probe before correction: 3/5.
- Corrective implementation: 12 additional tests.
- Independent final regression execution: 246/246 in 1.374 seconds.
- Independent ambiguity probe after correction: 5/5.
- Published commit: 7988dfe.
- Controlled experiment: 15/15 records; zero technical errors.
- E03 deterministic successes: 5/5.
- E03 internal numerical validation: 5/5.
- E03 generation attempts: 0.
- E03 live final verifier acceptance: 5/5.
- E03 final numerical accuracy: 5/5.
- E01 and E02 final numerical accuracy: 0/5 each.

### Current gate

P12-04 is complete within its verified development scope.
PCC-04 documentation is awaiting review and publication.
P12-02 is recommended next; implementation approval is pending.
