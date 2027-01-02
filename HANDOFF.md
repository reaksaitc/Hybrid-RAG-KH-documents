# Hybrid RAG for Khmer Documents
## Project Continuity and Assistant Handoff

Last updated: 2027-01-01
Project Leader: DIN Reaksa
Current checkpoint: PCC-01
Current phase: 09.5 - Enhanced Docker Runtime Verification
Next research phase: 10 - Source and Benchmark Verification

## 1. Instructions for the Next Assistant

You are the Project Assistant for an ongoing Khmer RAG
research and engineering project.

This is a continuation, not a new project.

Before proposing implementation changes, read:

1. HANDOFF.md
2. PLAN.md
3. TRACKING.md
4. RESEARCH.md
5. DECISIONS.md

Consult README.md and source code when necessary.

Working rules:

- Provide one executable Git Bash command at a time.
- Wait for the Project Leader's execution output.
- Review evidence before progressing.
- Do not repeat completed experiments unnecessarily.
- Do not restart the project.
- Do not create another Git branch.
- Prefer automated file edits over manual patching.
- Keep explanations clear and understandable.
- Distinguish implementation from verification.
- Preserve historical research evidence.
- Obtain approval before major architectural changes.
- Update project documentation at major checkpoints.

The Project Leader executes commands locally.

Do not claim that a command has executed unless its
output or other reliable evidence confirms execution.

## 2. Repository and Environment

Repository:
https://github.com/reaksaitc/Hybrid-RAG-KH-documents

Upstream:
https://github.com/doeunbunheng/Hybrid-RAG-KH-documents

Working branch:
reaksa

Local workspace:
D:\Hybrid-RAG-KH-documents

Git Bash workspace:
/d/Hybrid-RAG-KH-documents

Environment:

- Windows 11.
- Python 3.12.9.
- Existing virtual environment: .venv.
- Native Ollama.
- Docker Desktop with WSL2.
- CPU-only semantic reranking.
- Approximately 11.69 GB total system RAM.
- Limited available RAM during inference.
- Eight logical CPU threads.

Do not download additional large models without
checking resources and obtaining approval.

## 3. Project Objective

Build a reliable Khmer Retrieval-Augmented Generation
system for official Cambodian education policy documents.

The professor emphasized achieving the best possible
final outcome.

Prioritize:

- Answer correctness.
- Numerical correctness.
- Complete answers.
- Relevant evidence.
- Reliable citations.
- Appropriate abstention.
- Research reproducibility.

Architecture complexity alone is not the objective.

## 4. Current Knowledge Base

| Metric | Value |
|---|---:|
| Documents | 3 |
| Processed PDF pages | 377 |
| Indexed pages | 321 |
| Indexed passages | 3221 |
| Short passages | 1665 |
| Short passage proportion | 51.69% |

Documents:

- Education Strategic Plan.
- Teacher Policy Action Plan.
- Action Plan on Inclusive Education.

Local source storage:

data/pdfs/

Processed corpus:

data/processed/passages.jsonl

OCR:

- Tesseract Khmer pretrained model.
- 300 DPI.
- Single-column segmentation.
- Quality flags and source-page metadata.
- No project-specific OCR model fine-tuning.

## 5. Current Architecture

R01 - Lightweight Hybrid RAG:

- Character-trigram lexical retrieval.
- BGE-M3 dense retrieval.
- Hybrid score fusion.
- Section-aware ranking.
- Page diversification.
- Top 10 candidates.
- Top 3 evidence passages.
- Qwen2.5:3B generation.
- Standard numerical validation.
- Grounding verification.

R02 - Experimental semantic reranking:

- R01 retrieval.
- BGE Reranker V2 M3.
- Top 10 reranked candidates.
- Top 3 selected evidence passages.

R03 - Enhanced Hybrid RAG:

- R02 semantic reranking.
- Khmer question intent detection.
- Attribute-aware numerical grounding.
- Enhanced answer generation.
- Grounding verification.
- Independent CPU reranker subprocess.
- Streamlit configuration selector.

R01 remains the default.
R03 is the enhanced research configuration.
R04 has not been implemented.

## 6. Current Implementation Files

Core processing:

- src/download.py
- src/ingest.py
- src/quality.py
- src/chunk.py

Retrieval:

- src/retrieve.py
- src/rerank.py
- src/semantic_rerank.py
- src/semantic_worker.py

Answer generation:

- src/question_intent.py
- src/numeric_grounding.py
- src/context_filter.py
- src/answer.py
- src/verify.py
- src/pipeline.py

Application:

- app.py

Docker:

- Dockerfile
- Dockerfile.enhanced
- requirements-runtime.txt
- requirements-enhanced.txt
- compose.yaml
- compose.enhanced.yaml

Evaluation:

- evaluation/full_corpus.py
- evaluation/reranked_corpus.py
- evaluation/enhanced_corpus.py
- tests/test_numeric_grounding.py

## 7. Model and Runtime Configuration

Ollama models:

- bge-m3
- qwen2.5:3b

Semantic reranker:

BAAI/bge-reranker-v2-m3

Reranker settings:

- CPU.
- Maximum sequence length: 512.
- Batch size: 1.
- PyTorch threads: 4.
- Offline cached model loading.

Native model cache:

.venv/reranker-cache/

Cache size:

Approximately 2.14 GB.

Docker cache mount:

/models/reranker

Installed native dependencies:

torch==2.16.0
sentence-transformers==6.3.0
transformers==5.27.1
huggingface-hub==2.8.0
safetensors==0.8.0
tokenizers==0.23.3

Memory-conscious execution:

1. Retrieve candidates using BGE-M3.
2. Request Ollama model unloading.
3. Start isolated semantic reranker subprocess.
4. Return relevance scores.
5. Terminate subprocess.
6. Generate and verify answer using Qwen.

Explicit Python UTF-8 mode is required for reliable
Windows subprocess communication.

The current controller assumes a dedicated Ollama
instance and may unload all active Ollama models.

Concurrent request safety is unverified.

## 8. Historical Research Results

Development benchmark:

- 40 questions.
- 30 answerable.
- 10 unsupported.

| Metric | R01 | R02 | R03 |
|---|---:|---:|---:|
| Hit@1 | 40% | 60% | 60% |
| Hit@3 | 70% | 83.33% | 83.33% |
| MRR@10 | 0.5883 | 0.7312 | 0.7312 |
| Citation page hit | 36.67% | 53.33% | 46.67% |
| Correct abstention | 60% | 50% | 70% |
| False abstention | 30% | 23.33% | 33.33% |
| Numeric reference match | 15.38% | 15.38% | 15.38% |
| Inference errors | 3 | 0 | 0 |

Preliminary manual overall task success:

- R01: 40%.
- R02: 42.5%.
- R03: 50%.

These are provisional historical development results.

IMPORTANT:

- The benchmark has been used for iterative tuning.
- Original PDF reference verification is incomplete.
- It is not an independent held-out evaluation.
- Manual grading requires further verification.
- Historical evaluations precede the retry-control fix.
- Do not claim these metrics measure the corrected
  live implementation.

The main research finding is that the expected source
page is retrieved within Top 10 for 29/30 answerable
questions, but answer reliability remains much lower.

## 9. Verified Implementation Results

Numerical grounding:

- 18/18 unit tests passed.
- Current grounding focuses on reading and mathematics
  percentages, not generalized numerical reasoning.

Semantic worker:

- Native cached model loading passed.
- UTF-8 subprocess communication passed.
- Semantic scoring passed.
- Subprocess termination passed.

Live CLI:

- Full corpus of 3221 passages loaded.
- R03 successfully answered the PISA-D question.
- Reading: 8%.
- Mathematics: 10%.
- Citation: Teacher Policy Action Plan, PDF page 8.
- Attempts: 1.

Native Streamlit:

- R01 execution verified.
- R03 execution verified.
- Configuration selection verified.
- Citations and retrieval diagnostics displayed.

Single-question browser comparison:

R01:
- Abstained.
- 18.0 seconds.
- Zero citations.

R03:
- Returned both requested percentages.
- 41.2 seconds.
- One citation.

These values are single-question observations.

## 10. Current Docker State

Lightweight Docker deployment previously worked.

Enhanced Docker files have been created.

Compose override validation passed.

Latest enhanced Docker image build:

- Status: PASS.
- Build steps: 17/17.
- Duration: 235.1 seconds.
- CPU-only PyTorch installation: PASS.
- Enhanced dependencies installation: PASS.
- Image: hybrid-rag-kh-documents-rag-app:latest.

Image manifest:
sha256:955966856af7377d945d7f88aba309cbb726c73ccbe83ecec2f2dd34892be125

Enhanced Docker runtime verification:

PENDING.

Windows model cache compatibility inside Linux:

UNVERIFIED.

The lightweight and enhanced builds currently share
the same generated Docker image tag.

Avoid deleting existing Docker images, Ollama model
volumes or model caches.

## 11. Git and Artifact Preservation

Historical baseline checkpoint:

midterm-baseline-v1

Earlier frozen evaluation tag:

rag-eval-v1

The earlier evaluation tag was local; its remote push
was not confirmed.

The R03 stable checkpoint has not yet been created.

Current working changes include:

- app.py
- src/answer.py
- src/pipeline.py
- src/semantic_rerank.py
- src/semantic_worker.py
- evaluation/enhanced_corpus.py
- Dockerfile.enhanced
- requirements-enhanced.txt
- compose.enhanced.yaml
- Project continuity documentation.

Inspect git status before staging.

Do not use git add .

Detailed reports retained locally:

- evaluation/results/evidence-k3.json
- evaluation/results/evidence-k5.json
- evaluation/results/evidence-k8.json
- evaluation/results/semantic-reranking-e2e.json
- evaluation/results/enhanced-grounding-e2e.json

These reports may contain extracted source text.

Do not publish raw reports or document data before
reviewing source permissions.

Preserve aggregate research results separately.

## 12. Immediate Next Action

Phase 09.5:

Verify the enhanced Docker runtime.

First inspect:

- Current Docker services.
- Enhanced image dependency imports.
- Existing model cache availability.
- Existing Ollama model volume.
- Processed knowledge base mount.

Then execute one targeted R03 smoke test inside Docker.

Use the previously verified PISA-D question.

Expected source-text answer:

- Reading: 8%.
- Mathematics: 10%.
- Teacher Policy Action Plan, PDF page 8.

Do not repeat the full research benchmark for
Docker smoke testing.

If Docker runtime verification fails, diagnose the
specific failure without replacing the working
native implementation.

After Docker verification:

- Resolve or document image tag overlap.
- Preserve the historical research artifacts.
- Review intended Git changes.
- Commit approved source code and documentation.
- Push the existing reaksa branch.
- Create a stable R03 research checkpoint.
- Update HANDOFF.md and TRACKING.md.

## 13. Next Research Stage

Phase 10:

Source and benchmark verification.

Review all 40 development questions against
original PDFs.

Pay particular attention to:

- Q013 ambiguity.
- Budget values and units.
- Numerical table extraction.
- Unsupported-question classification.
- Exact document and PDF page references.

Preserve the original benchmark.
Create a versioned corrected development benchmark.

Phase 11:

Oracle evidence evaluation.

Compare:

A. Normal retrieved evidence.
B. Manually selected raw OCR evidence.
C. Manually verified source evidence.

Inspect generation before and after verification.

Determine whether failures originate from:

- OCR.
- Retrieval.
- Evidence selection.
- Context construction.
- Numerical grounding.
- Generator capability.
- Answer verification.
- Benchmark ambiguity.

Only then decide which R04 improvements to implement.

Potential R04 research:

- Table-aware extraction.
- Parent-child retrieval.
- Adaptive context construction.
- Generalized numerical facts.
- Controlled stronger-model comparison.

These are conditional proposals, not approved
implementation tasks.

## 14. Final Evaluation Requirements

Before declaring the project completed:

- Verify original source evidence.
- Establish a corrected baseline.
- Conduct controlled comparative experiments.
- Prepare and freeze unseen held-out questions.
- Evaluate the selected final configuration.
- Document failures and computational trade-offs.
- Obtain Project Leader approval.

Do not tune on the final held-out questions.

Do not present development results as independent
test accuracy.

## 15. Open Risks

- Low numerical reference match.
- Excessive false abstention.
- Incomplete source verification.
- OCR and table extraction errors.
- Narrow numerical attribute support.
- CPU latency.
- Limited system RAM.
- Unverified concurrent-request safety.
- Unverified enhanced Docker runtime.
- Historical metrics precede generation retry fix.
- Shared Docker image tag.
- Fresh independent evaluation pending.

## 16. Handoff Maintenance

Update this document after:

- Completing a major phase.
- Resolving a blocker.
- Changing the selected architecture.
- Completing an important evaluation.
- Creating a Git checkpoint.
- Preparing to change conversations.

The project repository and verified artifacts
are the source of truth.

The next assistant must continue from the latest
verified state, not restart the project.

## 17. Latest Diagnostic Update

Enhanced Docker build: PASS.
Docker service startup: PASS.
Linux model inference infrastructure: FUNCTIONAL.
Targeted Docker answer correctness: FAIL.

The expected source page was retrieved successfully.

Oracle evidence generation also abstained.

Internal diagnostics confirmed:

- Context filtering preserved the requested facts.
- Known-correct numerical answer passed validation.
- First generated response hallucinated 80%.
- Second generated response omitted one requested value.
- Numerical validators correctly rejected both responses.

The exact observed failure is answer generation,
not retrieval, for this diagnostic question.

No additional model downloads are approved.

Consider structured evidence extraction and deterministic
answer construction during the upcoming research stage.

Use Codex selectively for complex implementation tasks.
Keep simple commands and source verification manual.

The established workflow remains:
Execute -> Send output -> Analyze -> Verify -> Next step.

## Latest Published Checkpoint

Branch: reaksa
Published research commit: 62ef697
Published tag: r03-research-v1

Remote synchronization confirmed.

Current continuity checkpoint: COMPLETED.

Next task:
Phase 10.1 - Original source and benchmark verification.

Continue the existing human-Codex collaboration workflow.
Do not restart completed experiments.
Do not treat R03 as the final selected configuration.

## Phase 10 Completion

Development benchmark V2 created and structurally validated.

Benchmark:
evaluation/development-questions-v2.jsonl

Manifest:
evaluation/development-v2-manifest.json

Next active phase:
Phase 11 - Controlled oracle evidence evaluation.

The next major implementation task may be assigned
to Codex with a narrowly scoped implementation prompt.

Do not modify the historical benchmark.
Do not introduce R04 changes before controlled diagnostics.

## Phase 11 Continuity Checkpoint - PCC-02

Recorded: 2027-01-01T17:46:06.200286+00:00
Base commit: 91a20b36e52f07af6fcb68a39a9dc93f258be86e

### READ THIS SECTION FIRST

This is the latest continuity checkpoint.
It supersedes all older next-task instructions.

Repository:
https://github.com/reaksaitc/Hybrid-RAG-KH-documents

Upstream:
https://github.com/doeunbunheng/Hybrid-RAG-KH-documents

Local workspace:
D:/Hybrid-RAG-KH-documents

Branch: reaksa
Checkpoint base HEAD: 91a20b36e52f07af6fcb68a39a9dc93f258be86e

### Collaboration rules

- User is Project Leader with final approval authority.
- ChatGPT plans, analyzes, reviews and recommends.
- Codex handles narrowly scoped complex implementation.
- Conserve Codex usage.
- One executable task at a time.
- Provide copy-paste-ready Git Bash commands.
- Prefer automated edits over manual patching.
- Require Codex to provide a complete copy-paste-ready report.
- Do not create branches or restart completed work.
- Do not commit or push without authorization.

### Environment

Windows, Git Bash, Python 3.12.9 virtual environment,
native Ollama, Docker and CPU inference.

Local models: bge-m3 and qwen2.5:3b.
Cross-encoder: BAAI/bge-reranker-v2-m3, locally cached.
Limited RAM requires sequential model loading.
Do not download additional models without approval.

### Current architecture

Local PDFs in data/pdfs/.
Processed corpus and embedding cache in data/processed/.
Document registry in data/sources.json.

Download -> OCR -> quality screening -> chunking ->
hybrid retrieval -> semantic reranking -> context filtering ->
Qwen generation -> numerical grounding -> verification.

R01 lightweight configuration and R03 enhanced configuration
are preserved. Database integration is not implemented.

### Current checkpoint

P11-D01 generation diagnostics completed at bb02c7b.

Oracle evidence frozen and published before P11-D02.
P11-D02 starting commit: cbf6db9c.

P11-D02 unit-aware evaluator:
81/81 tests passed locally.
Committed locally; remote publication must be verified.

### EXACT NEXT TASK

Verify remote synchronization, then prepare P11-D03.

P11-D03 must implement the controlled experimental runner
for E01, E02 and E03 only.

Before implementation:
- Inspect existing pipeline and evaluation code.
- Inspect frozen evidence schemas and manifests.
- Verify the accepted evaluator interface.
- Define how to collect diagnostics and final verification
  outcomes consistently.
- Predeclare the numerical formatting policy.
- Keep scalar numeric scoring distinct from semantic scoring.
- Preserve unsupported and ambiguous evaluation outcomes.
- Establish safe checkpointing and result completeness checks.
- Scope changes and tests explicitly.

Use Codex for complex runner implementation and mocked tests.
Do not run the full live experiment before integration tests
and an approved pilot.

### Frozen artifacts

- evaluation/development-questions-v2.jsonl
- evaluation/development-v2-manifest.json
- evaluation/oracle-ocr-evidence-v1.jsonl
- evaluation/oracle-verified-evidence-v1.jsonl
- evaluation/oracle-evidence-manifest-v1.json
- evaluation/E03-source-review.md

All four content fingerprints were checked during PCC-02.

### Outstanding research limitations

No live oracle results yet.
No fresh independent held-out benchmark yet.
No final configuration selected.
OCR and numerical reasoning limitations remain.
Docker targeted answer correctness remains unresolved.

Proposed E04/E05 stronger GPT comparisons and database-backed
architecture are not yet authorized implementation tasks.

### Transfer instructions

Open a new chat in the same ChatGPT Project.
Provide the latest five documentation files.
Read HANDOFF.md first, then reconcile the Git working state.
Continue from the latest verified checkpoint.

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

### Latest continuation state

Repository:
https://github.com/reaksaitc/Hybrid-RAG-KH-documents

Working directory: D:/Hybrid-RAG-KH-documents
Branch: reaksa
Latest production implementation: a287a79
Environment: Python 3.12.9, native Ollama, local CPU reranker.
Regression tests: 139/139 passed.

Phase 11 experiment and semantic assessment are complete.
PCC-03 publication is the remaining closure requirement.

Approved assessment:
`evaluation/results/phase11-semantic-assessment-v1.json`

Raw full experiment:
`data/processed/oracle-experiments/full-v1.json`

### Collaboration protocol

- Project Leader: DIN Reaksa.
- ChatGPT: planning, research analysis and implementation review.
- Codex: selective complex implementation and automated testing.
- Work one approved task at a time.
- Prefer simple copy-paste commands for local verification.
- Never create new branches without approval.
- Every Codex task must return a concise, self-contained report
  including verdict, files, behavior, tests, limitations,
  Git diff/status and blockers.
- Codex must not commit or push without authorization.

### Continuation instructions

Read PLAN.md, TRACKING.md, RESEARCH.md, DECISIONS.md
and HANDOFF.md together.
Prioritize the latest checkpoint over historical entries.

Do not repeat completed experiments unnecessarily.
Preserve the current benchmark and historical artifacts.
The next proposed task is an evidence-driven R04 plan review,
followed by a separately authorized monetary filtering task.

### Artifact inventory

- `evaluation/results/phase11-semantic-assessment-v1.json`
  - SHA256: `f80ca3a04c0b76f5c8349909ab6d31fae3f3b087f98004ced9f2b87802cc988b`
- `data/processed/oracle-experiments/smoke-v1.json`
  - SHA256: `9f209cab52f206319a688addc661c9d65142026c9cd53714aad5ddbcbc27ebb7`
- `data/processed/oracle-experiments/pilot-v1.json`
  - SHA256: `f6fe1fa6b81a317706d685ac3eb4e3badf5ad7f95c059cd6abc170cb6b2bb3a1`
- `data/processed/oracle-experiments/pilot-v2.json`
  - SHA256: `39b4e0a642c2b6d63ba5d14e2b5ae32761c53f34f26990953e859f5b861e1ed4`
- `data/processed/oracle-experiments/full-v1.json`
  - SHA256: `b8916610df0cae83a71c1af7df57f2835fccf7805ba148976a12067f0f8bfa3e`
- `data/processed/oracle-experiments/full-v1-semantic-review.txt`
  - SHA256: `41d8c614cf47a3119c68824e8a855fb18661dd4ac7520af590116982294ce424`

Raw reports are local and must be backed up separately.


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

### Latest verified project state

Repository:
https://github.com/reaksaitc/Hybrid-RAG-KH-documents

Workspace: D:/Hybrid-RAG-KH-documents
Branch: reaksa
Latest implementation commit: 7988dfe
Environment: existing project .venv

Do not restart completed work or create a new branch.

### Collaboration rules

- Project Leader: exclusive approval authority, manual
  source verification and local execution.
- ChatGPT: Project Assistant for research, planning,
  diagnosis, review and focused implementation specifications.
- Codex: selective implementation and automated testing agent.
- Work one task at a time.
- Prefer copy-paste-ready Git Bash commands.
- Review actual execution evidence before proceeding.
- Use Codex selectively and conserve tokens.
- Every Codex completion report must be concise,
  self-contained and copy-paste-ready Markdown.
- Require changed files, interfaces, behavior, test counts,
  acceptance evidence, limitations, Git diff and status.
- No autonomous commit, push or unrelated implementation.

### Completed implementations

P12-01: 2ca6801
Document-aware monetary evidence filtering.

P12-08: 17b1118
Complete monetary context preservation.

P12-03: 68744ca
Strict structured responses and monetary format validation.
Accuracy regression documented; safeguards retained.

P12-04: 7988dfe
Deterministic strategy-budget extraction, including the
F12-07 multiline ambiguity correction.

### Latest acceptance evidence

- 246/246 independently executed regression tests.
- 5/5 independent ambiguity probe cases.
- Latest live experiment: 15/15 records; zero errors.
- E01 numerical accuracy: 0/5.
- E02 numerical accuracy: 0/5.
- E03 numerical accuracy: 5/5.
- E03 deterministic extraction: 5/5.
- E03 generation attempts: 0.
- E03 final verifier passed: 5/5.
- E03 expected document/page matches: 5/5.
- E03 mean generation stage: 4.37548 milliseconds.
- E03 mean total latency: 1.05600526 seconds.

### Next exact task

Review and publish PCC-04 documentation.

After publication, propose P12-02a:
read-only inspection of E01 retrieval evidence and existing
document/strategy ranking behavior for the five monetary
development questions.

Use existing reports before running additional inference.
Investigate whether the expected document and strategy
passages are available, ranked, selected or filtered out.

Do not implement P12-02 before diagnosis and approval.

### Remaining tasks

P12-02, P12-05, P12-06, P12-07, P12-09 and P12-10.

Fresh held-out evaluation is required before final
R04 performance claims.

### Artifact integrity

The four Phase 12 report fingerprints are recorded below.
They refer to local raw reports, not remotely backed-up data.

- `data/processed/oracle-experiments/p12-01-money-filter-v1.json`
  - Bytes: 8586201
  - Records: 15
  - SHA256: `7ed9d0dab97f6f37a0b6f639e2eb4dd9b55502544acfb0d723a88903e14b5a01`

- `data/processed/oracle-experiments/p12-08-money-context-v1.json`
  - Bytes: 8602773
  - Records: 15
  - SHA256: `59fe9683f1c28c1e85dee72db1eed8c8dbf2311a57ae90af2f2b277751a49db7`

- `data/processed/oracle-experiments/p12-03-structured-response-v1.json`
  - Bytes: 8601369
  - Records: 15
  - SHA256: `cdb9cbc0d6a0186577bd77dee55cb4d39c5d700737d87e52ff10033a0ad9370e`

- `data/processed/oracle-experiments/p12-04-deterministic-money-v1.json`
  - Bytes: 8613099
  - Records: 15
  - SHA256: `be3fa36a9ea90ff3007f8770eee5c0f223f6590690eae8ce42bb840bf68d7230`

Raw reports under data/processed remain Git-ignored.
Fingerprints do not constitute remote backups.
Separate research backups remain necessary.
