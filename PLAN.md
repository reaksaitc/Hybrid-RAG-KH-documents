# Hybrid RAG for Khmer Documents
## Master Research and Development Plan

Last updated: 2027-01-01
Branch: reaksa
Project status: Active research and development

## 1. Project Objective

Develop a reliable Khmer Retrieval-Augmented Generation
system capable of answering questions from official
Cambodian education policy documents.

The system must prioritize:

- Correctness
- Evidence relevance
- Numerical accuracy
- Answer completeness
- Source traceability
- Appropriate abstention
- Reproducibility
- Computational efficiency

The objective is not merely to build a functional chatbot,
but to investigate and improve the reliability of Khmer RAG.

## 2. Project Governance

Project Leader:
- Approves architectural decisions.
- Executes implementation commands.
- Reviews experimental evidence.
- Authorizes progression between phases.

Project Assistant:
- Supports research and technical planning.
- Proposes implementation changes.
- Reviews results and identifies limitations.
- Does not mark unverified tasks as completed.

Development rules:

- Continue on the existing reaksa branch.
- Preserve accepted configurations.
- Work one executable step at a time.
- Verify results before progressing.
- Avoid unnecessary model downloads.
- Do not hardcode benchmark answers.
- Keep research evidence reproducible.
- Distinguish development and held-out evaluation.
- Record important decisions and limitations.

## 3. Current System

### Knowledge Base

- Official Khmer education policy documents: 3
- Processed PDF pages: 377
- Indexed pages: 321
- Indexed passages: 3221
- OCR engine: Tesseract Khmer
- Dense embedding model: BGE-M3
- Generator: Qwen2.5:3B

### R01 - Lightweight Hybrid RAG

- Character-trigram lexical retrieval
- Dense semantic retrieval
- Hybrid score fusion
- Section-aware ranking
- Page-diverse candidate selection
- Standard answer generation
- Grounding verification

### R02 - Semantic Reranking Experiment

- R01 retrieval
- BGE Reranker V2 M3
- Candidate budget: 10
- Evidence budget: 3
- Standard answer generation

### R03 - Enhanced Hybrid RAG

- R02 semantic reranking
- Khmer question intent detection
- Attribute-aware numerical grounding
- Enhanced answer generation
- Automated answer verification
- Isolated CPU reranker subprocess
- Streamlit configuration selector

R01 remains the lightweight default.
R03 is the enhanced research configuration.

## 4. Historical Development Results

| Metric | R01 | R02 | R03 |
|---|---:|---:|---:|
| Retrieval Hit@1 | 40.00% | 60.00% | 60.00% |
| Retrieval Hit@3 | 70.00% | 83.33% | 83.33% |
| MRR@10 | 0.5883 | 0.7312 | 0.7312 |
| Citation page hit | 36.67% | 53.33% | 46.67% |
| Correct abstention | 60.00% | 50.00% | 70.00% |
| False abstention | 30.00% | 23.33% | 33.33% |
| Numeric reference match | 15.38% | 15.38% | 15.38% |
| Inference errors | 3 | 0 | 0 |

Evaluation dataset:

- Total questions: 40
- Answerable: 30
- Unsupported: 10

Important:

These are historical development results, not independent
held-out test accuracy.

The benchmark was used for iterative development.
Original source verification is incomplete.
The generation retry logic was corrected after these runs.

The corrected live implementation has passed a targeted
smoke test, but has not undergone a complete reevaluation.

## 5. Research Problem

The system can retrieve the expected source page in
29 of 30 answerable questions within the top 10 candidates.

However, answer correctness and numerical reference
matching remain considerably lower.

Potential bottlenecks include:

- Khmer OCR errors
- Fragmented source passages
- Missing headings and contextual information
- Incorrect table extraction
- Numerical attribute association
- Insufficient language model capacity
- Incorrect answer rejection
- Benchmark reference quality

Future improvements must be guided by controlled
failure analysis rather than architectural complexity.

## 6. Stage A - Functional System

| Phase | Task | Status |
|---|---|---|
| 01 | Document acquisition | Completed |
| 02 | OCR and quality assessment | Completed |
| 03 | Chunking and indexing | Completed |
| 04 | Hybrid retrieval | Completed |
| 05 | Baseline RAG implementation | Completed |
| 06 | Semantic reranking research | Completed |
| 07 | Numerical grounding research | Completed |
| 08 | Native pipeline and Streamlit integration | Smoke tested |
| 09.1 | Docker resource inspection | Completed |
| 09.2 | Enhanced Dockerfile | Completed |
| 09.3 | Compose override | Completed |
| 09.4 | Enhanced Docker build | Passed |
| 09.5 | Docker runtime verification | Pending |
| 09.6 | R03 checkpoint commit and push | Pending |

Stage A acceptance criteria:

- R01 remains available.
- R03 runs through the complete pipeline.
- Source citations are displayed.
- Khmer Unicode is preserved.
- Cached model weights are reused.
- Enhanced Docker runtime is verified.
- Remaining limitations are documented.

## 7. Stage B - Research and Optimization

### Phase 10 - Source and Benchmark Verification

Objectives:

- Inspect original PDF evidence.
- Verify reference answers.
- Verify page numbers and numerical units.
- Identify ambiguous questions.
- Separate answerable and unsupported questions.
- Freeze a corrected development benchmark.

Acceptance criteria:

- Reference answers are supported by original sources.
- Numerical values and units are verified.
- Ambiguous questions are resolved or excluded.
- Benchmark revisions are documented.

### Phase 11 - Oracle Evidence Evaluation

Objectives:

- Supply manually verified evidence directly to the LLM.
- Compare normal retrieval with oracle evidence.
- Compare raw OCR with corrected evidence.
- Inspect generation and verification separately.
- Identify the dominant failure causes.

Acceptance criteria:

- Same questions and controlled generation settings.
- Evidence differences explicitly documented.
- Errors classified by responsible pipeline stage.
- Recommendations supported by measured results.

### Phase 12 - Document Understanding

Conditional on Phase 11 findings.

Investigate:

- Targeted OCR correction
- Layout-aware document extraction
- Table structure preservation
- Numerical unit preservation
- Section and heading metadata

### Phase 13 - Adaptive Context Construction

Conditional on Phase 11 findings.

Investigate:

- Parent-child retrieval
- Neighboring passage expansion
- Section-aware context reconstruction
- Adaptive evidence budgets

### Phase 14 - Generalized Numerical Grounding

Conditional on Phase 11 findings.

Investigate structured numerical facts containing:

- Indicator
- Population
- Year
- Assessment or policy category
- Value
- Unit
- Source document
- PDF page

Avoid benchmark-specific answer rules.

### Phase 15 - Controlled Generator Comparison

Conditional on evidence and resource availability.

Compare:

- Existing local Qwen2.5:3B
- Stronger multilingual reference model

Both models must receive equivalent source evidence.

External API usage requires explicit approval.

### Phase 16 - R04 Comparative Evaluation

R04 is a proposed research configuration.

Only integrate components that demonstrate meaningful
improvements through controlled experiments.

Compare:

- R01 lightweight baseline
- R02 semantic reranking experiment
- R03 enhanced research configuration
- R04 candidate configuration

Evaluate accuracy, citations, abstention, latency,
numerical correctness and resource requirements.

## 8. Stage C - Final Academic Outcome

### Phase 17 - Independent Held-Out Evaluation

- Prepare unseen questions.
- Verify original source evidence.
- Freeze the final evaluation set before testing.
- Prevent evaluation leakage.
- Evaluate the selected final configuration.
- Document failures and limitations.

### Phase 18 - Final Deployment and Documentation

- Select final configuration based on evidence.
- Verify application functionality.
- Verify deployment requirements.
- Update README.md.
- Complete research report.
- Prepare presentation and defense.
- Publish final project checkpoint.

## 9. Proposed Performance Targets

These are aspirational engineering targets, not
guaranteed outcomes or professor grading requirements.

| Metric | Historical R03 | Target |
|---|---:|---:|
| Retrieval Hit@1 | 60.00% | 75% |
| Retrieval Hit@3 | 83.33% | 90% |
| Citation page hit | 46.67% | 80% |
| Numeric reference match | 15.38% | 75% |
| Correct abstention | 70.00% | 90% |
| Overall task success | 50.00% preliminary | 80% |

Performance on verified unseen questions takes priority
over improving scores on previously studied questions.

## 10. Current Limitations

- Original source verification is incomplete.
- Some benchmark references may be ambiguous.
- OCR errors remain.
- Table and budget understanding remain weak.
- Numerical grounding supports limited attributes.
- False abstention remains relatively high.
- CPU inference introduces substantial latency.
- Concurrent request safety is unverified.
- Enhanced Docker runtime is not yet smoke tested.
- Independent held-out evaluation remains pending.
- Fresh installation and model acquisition are not fully verified.

## 11. Immediate Next Actions

1. Complete project continuity documentation.
2. Verify enhanced Docker runtime.
3. Preserve the working R03 configuration.
4. Commit and push the stable checkpoint.
5. Start source and benchmark verification.
6. Conduct oracle evidence evaluation.
7. Develop evidence-driven R04 improvements.

## 12. Continuity Documents

- PLAN.md: Master roadmap.
- TRACKING.md: Current progress and task verification.
- RESEARCH.md: Experimental configurations and results.
- DECISIONS.md: Technical decision register.
- HANDOFF.md: Current project state and next actions.
- README.md: Public project documentation.

Update these documents at major checkpoints so that
development can continue across multiple conversations.

## Phase 11 Continuity Checkpoint - PCC-02

Recorded: 2027-01-01T17:46:06.200286+00:00
Base commit: 91a20b36e52f07af6fcb68a39a9dc93f258be86e

This checkpoint supersedes earlier next-task instructions.

### Current roadmap

- Phase 10: Completed with documented limitations.
- Phase 11.1: Implementation inventory completed.
- Phase 11.2: Controlled experimental protocol completed.
- P11-D01: Generation diagnostics completed.
- Oracle evidence preparation: Completed and frozen.
- P11-D02: Unit-aware evaluator locally verified.
- P11-D03: Oracle experimental runner pending.
- Integration testing: Pending.
- Pilot experiment: Pending.
- Full controlled experiment: Pending.
- Research analysis and R04 recommendations: Pending.

### Controlled configurations

| ID | Generator | Evidence |
|---|---|---|
| E01 | Qwen2.5:3B | Normal R03 retrieval |
| E02 | Qwen2.5:3B | Manually selected raw OCR |
| E03 | Qwen2.5:3B | Source-corrected oracle evidence |
| E04 | Stronger GPT model | Same evidence as E03; proposed |
| E05 | GPT document assistant | Original PDFs; proposed |

E04 and E05 require separate approval, privacy and cost review.
Complete E01-E03 before expanding the research scope.

### Future architecture proposal

Current storage uses local PDFs, JSONL passages and cached
embeddings. A future database-backed architecture could use:

- MinIO for original documents.
- PostgreSQL for metadata and extracted text.
- pgvector for indexed semantic retrieval.
- FastAPI for AI processing.
- Optional NestJS and Next.js application services.

This is a proposal, not an approved implementation task.
Prioritize accuracy experiments before infrastructure expansion.

Phases 12-18 remain conditional on measured results.
Do not select a final configuration prematurely.
