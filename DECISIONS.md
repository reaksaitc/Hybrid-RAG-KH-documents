# Hybrid RAG for Khmer Documents
## Technical Decision Register

Last updated: 2027-01-01
Branch: reaksa
Project Leader: DIN Reaksa

## 1. Purpose

Preserve important project decisions, supporting evidence,
trade-offs, limitations and approval requirements.

This register prevents repeated discussions and
unnecessary architectural changes across conversations.

## 2. Decision Status

- ACTIVE: Current project decision.
- PROVISIONAL: Recommended but subject to further evidence.
- CONDITIONAL: Requires experimental justification.
- SUPERSEDED: Replaced by a documented later decision.
- PENDING: Requires Project Leader approval.

Historical decisions must remain traceable.

## D001 - Existing Repository and Branch

Status: ACTIVE

Decision:

Continue development in the existing repository:

https://github.com/reaksaitc/Hybrid-RAG-KH-documents

Working branch:

reaksa

Rationale:

- Preserve existing implementation.
- Preserve Git history.
- Avoid unnecessary repository duplication.
- Maintain continuity with previous experiments.

Do not create another branch or repository without
Project Leader approval.

## D002 - Project Governance

Status: ACTIVE

Decision:

The Project Leader controls implementation approval
and progression between major project phases.

The Project Assistant proposes changes, evaluates
evidence and provides executable implementation guidance.

Development follows one executable step at a time.

Do not mark tasks as verified without supporting evidence.

## D003 - Research Objective

Status: ACTIVE

Decision:

Prioritize reliable Khmer document question answering,
rather than architecture complexity alone.

Primary objectives:

- Correct answers.
- Complete answers.
- Relevant evidence.
- Accurate numerical associations.
- Appropriate abstention.
- Source traceability.
- Reproducibility.

Rationale:

The professor emphasized trying to achieve the best
possible final outcome.

The final research contribution should be supported
by measurable evidence.

## D004 - Knowledge Base Scope

Status: ACTIVE

Decision:

Preserve the three existing official Cambodian
education policy documents.

Current corpus:

- 377 processed PDF pages.
- 321 indexed pages.
- 3221 indexed passages.

Do not expand the document collection merely to
increase dataset size.

Improve extraction and answer reliability first.

## D005 - Khmer OCR

Status: ACTIVE

Decision:

Use Tesseract with its pretrained Khmer language model
as the existing OCR baseline.

Selected configuration:

- 300 DPI.
- Single-column segmentation.
- Page-level provenance.
- OCR confidence and quality flags.

Rationale:

Existing experiments demonstrated functional extraction
and improved engine confidence on a small pilot.

Limitations:

- OCR accuracy is not independently established.
- Tables may lose structural relationships.
- Source extraction errors remain.

Future OCR changes require controlled evaluation.

## D006 - Structural Chunking

Status: ACTIVE

Decision:

Preserve the existing page-aware structural
chunking implementation as the baseline.

Rationale:

- Retains source-page traceability.
- Supports document citations.
- Avoids uncontrolled cross-page mixing.

Limitations:

Approximately 51.69% of indexed passages are short.

Parent-child retrieval and context expansion remain
conditional research improvements.

## D007 - Hybrid Retrieval

Status: ACTIVE

Decision:

Retain the existing hybrid retrieval approach:

- Character-trigram lexical similarity.
- BGE-M3 dense embeddings.
- Equal-weight normalized score fusion.
- Section-aware ranking.
- Page-diverse candidate selection.

Rationale:

Lexical and semantic retrieval provide complementary
matching behavior.

The existing pipeline is functional and reproducible
within the current environment.

Do not replace retrieval components without evidence.

## D008 - Candidate and Evidence Budgets

Status: PROVISIONAL

Decision:

Use candidate_k=10 and evidence_k=3 for R03.

Rationale:

Historical development experiments showed that
increasing evidence size from 3 to 5 or 8 improved
page coverage but did not consistently improve answers.

A small evidence budget also reduces generation cost.

Future adaptive evidence selection is conditional
on context construction experiments.

## D009 - Semantic Reranker

Status: ACTIVE

Decision:

Use BAAI/bge-reranker-v2-m3 in R03.

Settings:

- CPU.
- Maximum sequence length: 512.
- Batch size: 1.
- PyTorch threads: 4.
- Cached model weights.

Historical development results:

- Hit@1 improved from 40% to 60%.
- Hit@3 improved from 70% to 83.33%.
- MRR@10 improved from 0.5883 to 0.7312.

Trade-offs:

- Additional memory consumption.
- Additional latency.
- Some individual retrieval rankings worsened.

The reranker is retained because the overall
development retrieval results improved.

## D010 - Local Answer Generator

Status: ACTIVE

Decision:

Preserve Qwen2.5:3B as the local generator and verifier.

Rationale:

- Compatible with existing Ollama environment.
- Already downloaded and tested.
- Supports local inference.
- Avoids external API dependence.

Limitations:

- Complex Khmer reasoning remains imperfect.
- Numerical and table understanding remain weak.

A stronger generator may be evaluated using
equivalent evidence before replacement is considered.

## D011 - Enhanced Numerical Grounding

Status: PROVISIONAL

Decision:

Retain question intent detection and attribute-aware
percentage validation in R03.

Rationale:

The original validation could accept an incorrect
numerical value merely because it appeared in evidence.

The enhanced module addresses selected cases of:

- Wrong numerical attributes.
- Missing requested values.
- Reversed value associations.
- Selected year constraints.
- Selected negation patterns.

Evidence:

- 18 numerical grounding unit tests passed.
- Selected live multiple-value questions succeeded.

Limitations:

- Current attribute support is narrow.
- Numerical reference matching remains 15.38%
  in historical development experiments.
- Generalized numerical reasoning is not established.

Do not hardcode answers to benchmark questions.

## D012 - Grounding and Abstention

Status: ACTIVE

Decision:

Prefer an explicit abstention over an unsupported
or misleading answer.

However, excessive abstention is also a failure
for genuinely answerable questions.

Evaluate both:

- Correct abstention.
- False abstention.

The system must balance answer coverage with
answer reliability.

## D013 - Dual Configuration Support

Status: ACTIVE

Decision:

Preserve two selectable live configurations.

R01:
Lightweight Hybrid RAG.

R03:
Enhanced Hybrid RAG.

R01 remains the default because of its lower
computational requirements.

R03 remains the recommended enhanced research
configuration, not the final validated model.

R02 remains an experimental reference configuration.

## D014 - Memory-Conscious Execution

Status: ACTIVE

Decision:

Execute the semantic reranker in an isolated
Python subprocess.

Workflow:

1. Retrieve candidate passages.
2. Request Ollama model unloading.
3. Load the semantic reranker in a child process.
4. Score candidate passages.
5. Return ranking results.
6. Terminate the child process.
7. Execute Qwen answer generation.

Rationale:

The available laptop RAM is limited.

Subprocess termination avoids retaining the reranker
inside the long-running application process.

Trade-offs:

- Repeated model-loading overhead.
- Higher end-to-end latency.
- Concurrent-request safety remains unverified.

The current controller assumes a dedicated Ollama
instance and can unload active models.

Do not advertise multi-user production support.

## D015 - Khmer Unicode Communication

Status: ACTIVE

Decision:

Use explicit Python UTF-8 mode for semantic
reranker subprocess communication.

Rationale:

Windows subprocess execution initially encountered
encoding and tokenization errors.

Explicit UTF-8 mode resolved the observed errors.

Preserve this behavior in future deployment changes.

## D016 - Evaluation Report Persistence

Status: ACTIVE

Decision:

Write intermediate evaluation results to a separate
checkpoint file.

Validate the complete question set before replacing
the final report atomically.

Rationale:

An earlier incomplete evaluation overwrote an
existing report with only two question records.

Final reports must preserve:

- Complete question identifiers.
- Aggregate metrics.
- Configuration information.
- Evaluation integrity.

Do not silently overwrite accepted research evidence.

## D017 - Generation Retry Correction

Status: ACTIVE

Decision:

Preserve the corrected retry-control structure
in src/answer.py.

Rationale:

An incorrectly placed else statement could terminate
generation retries prematurely.

The correction restored the original conditional
structure and preserved enhanced instructions.

Historical R02 and R03 evaluations were performed
before this correction.

Their metrics must not be presented as measurements
of the corrected implementation.

Direct retry regression testing remains pending.

## D018 - Docker Deployment Strategy

Status: ACTIVE

Decision:

Preserve separate lightweight and enhanced
Docker build configurations.

Files:

- Dockerfile
- requirements-runtime.txt
- compose.yaml
- Dockerfile.enhanced
- requirements-enhanced.txt
- compose.enhanced.yaml

Use CPU-only PyTorch for the enhanced runtime.

Reuse existing model caches and Ollama volumes.

Evidence:

Enhanced Docker build passed in 235.1 seconds.

Limitations:

- Enhanced runtime smoke test remains pending.
- Cross-platform model cache loading remains unverified.
- Lightweight and enhanced builds currently share
  a generated image tag.
- Fresh installation is not fully verified.

Do not delete existing model volumes or caches
without explicit approval.

## D019 - Dependency Preservation

Status: ACTIVE

Decision:

Preserve the tested native reranker dependency
versions unless compatibility evidence requires changes.

Current versions:

torch==2.16.0
sentence-transformers==6.3.0
transformers==5.27.1
huggingface-hub==2.8.0
safetensors==0.8.0
tokenizers==0.23.3

The enhanced Linux image installed its configured
dependencies successfully.

Runtime compatibility still requires verification.

## D020 - Development Benchmark Classification

Status: ACTIVE

Decision:

Treat the existing 40-question benchmark as
development data.

Composition:

- 30 answerable questions.
- 10 unsupported questions.

Rationale:

The dataset has been repeatedly used for tuning
and failure diagnosis.

It is no longer an independent held-out test set.

Preserve historical benchmark versions.

Do not claim independent test accuracy using
this development dataset.

## D021 - Source Verification Before Further Tuning

Status: ACTIVE

Decision:

Verify original PDF evidence before implementing
major R04 improvements.

Required checks:

- Reference answer correctness.
- Source document.
- PDF page.
- Numerical units.
- Population and year.
- Question ambiguity.
- Unsupported-question classification.

Rationale:

Incorrect evaluation references can produce
misleading experimental conclusions.

Q013 and table-budget questions require particular review.

## D022 - Oracle Evidence Evaluation

Status: ACTIVE

Decision:

Conduct controlled oracle evidence experiments
before selecting major R04 components.

Compare:

- Normal retrieved evidence.
- Manually selected raw OCR evidence.
- Manually verified source evidence.
- Alternative context construction where justified.

Record generation before and after verification.

Rationale:

The expected source page appears within the
top ten candidates for 29 of 30 answerable questions,
yet answer reliability remains substantially lower.

Oracle experiments can help distinguish retrieval,
extraction, context, generation and verification failures.

## D023 - R04 Research Development

Status: CONDITIONAL

Decision:

R04 is a proposed extension of R03.

Potential improvements:

- Layout-aware OCR.
- Structured table extraction.
- Parent-child retrieval.
- Adaptive context construction.
- Generalized numerical grounding.
- Alternative generator evaluation.

Do not implement every proposed component automatically.

Each component requires:

- Explicit hypothesis.
- Controlled experiment.
- Measurable benefit.
- Regression assessment.
- Acceptable computational cost.
- Project Leader approval.

## D024 - External Models and APIs

Status: PENDING

Decision:

No external API or additional large model is approved
by default.

A controlled generator comparison may be useful,
but requires review of:

- Model availability.
- Computational requirements.
- API cost.
- Source data permissions.
- Privacy.
- Reproducibility.
- Project requirements.

Avoid downloading unnecessary models.

## D025 - Independent Held-Out Evaluation

Status: ACTIVE

Decision:

Prepare and freeze a fresh verified evaluation set
before final system assessment.

The held-out questions must not be used for
development tuning.

Measure:

- Answer correctness.
- Numerical correctness.
- Citation correctness.
- Retrieval performance.
- Correct abstention.
- False abstention.
- Latency.
- Resource requirements.

Final conclusions must distinguish development
results from held-out results.

## D026 - Research Data and Git Hygiene

Status: ACTIVE

Decision:

Preserve source-containing raw evaluation reports
locally unless publication permissions are reviewed.

Do not commit automatically:

- Downloaded PDF files.
- Processed document corpus.
- Model weights.
- Virtual environments.
- Credentials.
- Detailed reports containing extracted source text.

Use explicit git add paths rather than git add .

Aggregate metrics and appropriate research
documentation may be published after review.

## D027 - Project Continuity

Status: ACTIVE

Decision:

Store persistent project state in:

- PLAN.md
- TRACKING.md
- RESEARCH.md
- DECISIONS.md
- HANDOFF.md

Maintain README.md as the public project documentation.

The repository and verified research artifacts
are the source of truth.

New conversations must read the handoff and relevant
documentation before proposing further implementation.

Do not rely on conversation memory alone.

## D028 - Final Configuration Selection

Status: PENDING

Decision:

Do not declare R03 or proposed R04 the final
validated configuration prematurely.

Final selection requires:

- Verified source benchmark.
- Corrected implementation baseline.
- Controlled comparative experiments.
- Independent held-out evaluation.
- Deployment verification.
- Explicit Project Leader approval.

Preserve R03 as the next stable research checkpoint.

## 3. Future Decision Template

Decision ID:
Date:
Status:
Problem:
Alternatives considered:
Selected decision:
Supporting evidence:
Expected benefit:
Trade-offs:
Acceptance criteria:
Project Leader approval:
Related implementation:
Related evaluation artifacts:

## 4. Current Approval Requirements

Project Leader approval is required before:

- Changing the working branch.
- Replacing the document corpus.
- Replacing major AI models.
- Using external APIs.
- Publishing restricted source content.
- Deleting historical research evidence.
- Selecting the final research configuration.
- Declaring the project completed.

## 5. Current Decision Summary

Preserve R01 and R03.

Complete Docker runtime verification.

Establish a stable research checkpoint.

Verify benchmark sources.

Conduct oracle evidence experiments.

Only then select evidence-supported R04 improvements.

The final objective is reliable and reproducible
Khmer RAG, not unnecessary system complexity.

## D029 - Selective Human and AI Agent Collaboration

Status: ACTIVE

The Project Leader performs manual source verification,
simple terminal commands, experimental execution,
academic interpretation and final approval.

ChatGPT coordinates research, designs experiments,
analyzes outputs and reviews implementation evidence.

Codex is selectively assigned complex implementation,
multi-file modifications, automation and testing tasks.

Do not delegate the entire project to Codex.

Conserve AI agent usage through narrowly scoped tasks
with explicit acceptance criteria.

Development workflow:

1. Define and analyze the task.
2. Assign manual or Codex-assisted execution.
3. Execute one task at a time.
4. Return execution evidence to ChatGPT.
5. Review results before progressing.
6. Update project documentation at major checkpoints.

Continue the current ChatGPT conversation until its
practical limit, using persistent project documentation
to support future conversation continuity.

## D030 - Freeze Development Benchmark V2

Status: ACTIVE

Preserve the historical benchmark unchanged.

Use development-questions-v2.jsonl for upcoming
controlled oracle experiments and R04 development.

Use development-v2-manifest.json to verify integrity.

Unsupported labels remain provisional.

Do not compare V2 metrics directly against historical
V1 metrics without a controlled reevaluation.

Any future benchmark corrections require a new version.

## Phase 11 Continuity Checkpoint - PCC-02

Recorded: 2027-01-01T17:46:06.200286+00:00
Base commit: 91a20b36e52f07af6fcb68a39a9dc93f258be86e

### Phase 11 decision register supplement

D031 - Controlled oracle protocol
Status: ACTIVE.
Compare E01-E03 before introducing R04 changes.

D032 - Optional generation diagnostics
Status: ACTIVE.
Preserve existing production behavior and return contracts.
Diagnostics remain optional and caller-owned.

D033 - Oracle evidence freeze
Status: ACTIVE.
Preserve E02 and E03 with their SHA-256 fingerprints.
Future corrections require a new version.
E03 is approved for controlled development experiments,
not certified transcription.

D034 - Standalone unit-aware evaluator
Status: ACTIVE FOR LOCAL VERIFICATION.
Keep research evaluation separate from production grounding.
Use explicit numerical formatting policies.
Return unsupported or ambiguous outcomes conservatively.

D035 - Codex completion reports
Status: ACTIVE.
Every Codex assignment must require one self-contained,
copy-paste-ready completion report containing:
task ID, verdict, starting checkpoint, changed files,
interfaces, acceptance evidence, test counts, limitations,
blockers, diff statistics and final Git status.

Codex must stop before commit or push unless authorized.

D036 - Stronger LLM comparison
Status: PROPOSED.
Consider E04 with equivalent evidence and E05 with original
documents. External models and APIs require explicit approval.

D037 - Database-backed document architecture
Status: PROPOSED.
Consider MinIO, PostgreSQL and pgvector after accuracy
diagnostics. Do not expand infrastructure scope prematurely.

D038 - Documentation continuity
Status: ACTIVE.
Update PLAN, TRACKING, RESEARCH, DECISIONS and HANDOFF at
major checkpoints and before transferring conversations.
Preserve previous research history.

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

### Decisions following PCC-02

- D039: Accept P11-D03 controlled experiment runner.
- D040: Accept P11-F01 targeted Ollama lifecycle repair.
- D041: Accept pilot-v2 technical validation.
- D042: Execute full controlled oracle experiment.
- D043: Accept the 90-record semantic assessment against
  frozen development V2 references.
- D044: Persist semantic grades separately from the original report.
- D045: Publish PCC-03 and preserve historical experiment artifacts.

Proposed R04 priorities are recorded for planning only.
No individual R04 implementation task is authorized yet.

Project Leader retains exclusive task and phase approval authority.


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

### Decisions following PCC-03

- D046: Accept and publish P12-01 document-aware monetary
  eligibility filtering.
- D047: Accept and publish P12-08 complete monetary context
  preservation.
- D048: Accept and publish P12-03 strict structured response
  and monetary formatting safeguards.
- D049: Retain P12-03 safeguards while recording the observed
  numerical accuracy regression.
- D050: Prioritize conservative deterministic extraction
  over repeated monetary prompt changes.
- D051: Authorize the historical LLM-context test fixture
  adjustment to mock the new extractor off without changing
  original assertions or expected behavior.
- D052: Block P12-04 publication after independent
  multiline ambiguity probe failures.
- D053: Accept F12-07 corrective implementation after
  independent regression and ambiguity verification.
- D054: Accept and publish P12-04 at 7988dfe.
- D055: Close P12-04 within its verified development scope
  after live diagnostic confirmation of five deterministic
  successes, zero generation attempts and five verifier passes.

### Checkpoint decisions proposed for acceptance

- D056: Publish PCC-04 after reviewing documentation changes.
- D057: Prioritize read-only P12-02a document and strategy
  scope diagnosis after PCC-04 publication.

D056 and D057 are approved by the Project Leader. D057 authorizes read-only diagnosis only.

### Preserved safeguards

- Never weaken numerical grounding solely to increase accuracy.
- Never treat false or malformed answerable flags as true.
- Never infer missing monetary units.
- Never modify frozen development evidence to pass tests.
- Preserve historical unsuccessful experiments.
- Preserve downstream final verification.
- No automatic authorization of pending tasks.

Project Leader retains exclusive task and phase approval authority.
