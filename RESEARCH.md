# Hybrid RAG for Khmer Documents
## Research Record and Experimental Evidence

Last updated: 2027-01-01
Branch: reaksa
Research status: Active

## 1. Research Objective

Investigate methods for improving the reliability of
Retrieval-Augmented Generation for Khmer education
policy documents.

The research focuses on:

- Khmer document extraction quality
- Hybrid information retrieval
- Semantic evidence reranking
- Context completeness
- Numerical attribute association
- Answer grounding and verification
- Appropriate abstention
- Computational efficiency

The primary outcome is answer reliability rather than
architecture complexity alone.

## 2. Research Questions

RQ1:
Does hybrid retrieval improve Khmer evidence retrieval
compared with lexical or dense retrieval alone?

RQ2:
Does multilingual semantic reranking improve the
ranking of relevant evidence?

RQ3:
Can question intent detection and attribute-aware
grounding reduce incorrect numerical answers?

RQ4:
What are the major remaining causes of answer failure?

RQ5:
How can answer reliability be improved without
unacceptable computational overhead?

RQ6:
Do improvements generalize to independently verified,
previously unseen questions?

RQ4, R5 and RQ6 remain open research questions.

## 3. Knowledge Base

### 3.1 Documents

The current corpus contains three Cambodian education
policy documents:

1. Education Strategic Plan.
2. Teacher Policy Action Plan.
3. Action Plan on Inclusive Education.

Document acquisition uses a source registry,
PDF validation and SHA256 checksums.

### 3.2 Processing Statistics

| Metric | Value |
|---|---:|
| Source documents | 3 |
| Processed PDF pages | 377 |
| Indexed pages | 321 |
| Indexed passages | 3221 |
| Education Strategic Plan passages | 2667 |
| Teacher Policy Action Plan passages | 330 |
| Inclusive Education passages | 224 |
| Short passages | 1665 |
| Short passage proportion | 51.69% |
| Mean passage length in characters | 171.23 |

Not all processed pages are suitable for indexing.

OCR confidence is an engine-generated estimate,
not a verified character recognition accuracy metric.

### 3.3 OCR Configuration

- Tesseract Khmer OCR.
- Pretrained Khmer language model.
- Rendering resolution: 300 DPI.
- Selected segmentation: single-column mode.
- Structural page-aware chunking.
- Page-level provenance preservation.

The OCR model was not fine-tuned by this project.

A five-page pilot showed an increase in mean OCR
confidence from approximately 72.4 to 78.2 after
changing segmentation settings.

This small pilot does not establish corpus-wide
OCR accuracy.

## 4. System Configurations

### R01 - Lightweight Hybrid RAG

- Character-trigram lexical similarity.
- BGE-M3 dense embedding retrieval.
- Equal-weight normalized hybrid fusion.
- Section-aware ranking.
- Page-diverse candidate selection.
- Candidate budget: 10.
- Evidence budget: 3.
- Qwen2.5:3B generation.
- Standard numerical validation.
- Grounding verification.

### R02 - Semantic Reranking Experiment

R01 plus:

- BAAI/bge-reranker-v2-m3.
- Semantic reranking of 10 candidates.
- Selection of the top 3 reranked passages.

R02 is an experimental configuration.

### R03 - Enhanced Hybrid RAG

R02 plus:

- Khmer question intent detection.
- Multiple-value question handling.
- Attribute-aware percentage grounding.
- Enhanced generation instructions.

Live deployment additionally introduces:

- Isolated semantic reranker subprocess.
- UTF-8 subprocess communication.
- Ollama model unloading.
- Streamlit configuration selection.

The live implementation includes a later
generation retry-control correction.

### R04 - Proposed Research Configuration

Not yet implemented.

Potential components:

- Layout-aware document extraction.
- Table-aware evidence processing.
- Parent-child retrieval.
- Adaptive context construction.
- Structured numerical facts.
- Improved claim verification.
- Controlled generator comparison.

R04 components require supporting experimental evidence.

## 5. Evaluation Dataset History

### 5.1 Early Pilot Evaluation

The initial pilot used a small set of manually
prepared source passages and questions.

A second small evaluation set used passages from
the same Education Strategic Plan document.

These early evaluations were useful for implementation
debugging but are insufficient to establish general
system performance.

### 5.2 Forty-Question Development Benchmark

The later benchmark contains:

- 30 answerable questions.
- 10 unsupported questions.
- 40 total questions.

Files:

- evaluation/independent-questions.jsonl
- data/independent/passages.jsonl

Despite the historical filename, this dataset must
now be treated as a development benchmark.

It has been repeatedly used to diagnose and improve
the system.

It is not an independent held-out test dataset.

### 5.3 Benchmark Limitations

- Reference answers are not fully source verified.
- Some source passages were manually condensed.
- Several questions concern related facts.
- Budget units and table values require verification.
- Q013 contains potentially ambiguous section wording.
- Unsupported labels were initially based on selected
  evidence and may require full-document verification.

These limitations must be addressed in Phase 10.

## 6. Evaluation Metrics

### Retrieval Hit@K

Proportion of answerable questions for which
the expected source page appears among the first K
retrieval results.

Page-level matching does not guarantee that the
exact answer-bearing passage was retrieved.

### Mean Reciprocal Rank

Mean reciprocal position of the first result
matching the expected source page.

MRR@10 assigns zero when the expected page
does not appear within the first ten candidates.

### Citation Page Hit

Proportion of answerable questions whose returned
citations include the expected source page.

This does not establish claim-level correctness.

### Numerical Reference Match

Whether expected numerical reference values
appear in the generated response according
to the existing evaluation implementation.

This metric does not fully validate:

- Subject-value associations.
- Units.
- Population.
- Year.
- Semantic correctness.

### Correct Abstention

Proportion of unsupported questions for which
the system refuses to provide an unsupported answer.

### False Abstention

Proportion of answerable questions for which
the system abstains.

### Manual Semantic Correctness

Preliminary human-assisted grading:

- Correct.
- Partially correct.
- Incorrect.
- Abstained.
- Inference error.

Manual grading must eventually use verified references
and a consistent documented evaluation rubric.

## 7. Evidence Budget Experiment

Historical full-corpus hybrid retrieval experiments:

| Metric | K=3 | K=5 | K=8 |
|---|---:|---:|---:|
| Candidate page hit | 86.67% | 93.33% | 96.67% |
| Selected evidence page hit | 60.00% | 86.67% | 96.67% |
| Citation page hit | 36.67% | 40.00% | 33.33% |
| Correct abstention | 60.00% | 70.00% | 70.00% |
| False abstention | 30.00% | 36.67% | 40.00% |
| Numeric reference match | 15.38% | 15.38% | 15.38% |
| Inference errors | 3 | 1 | 0 |
| Mean generation/evaluation latency per question | 4.372 s | 4.278 s | 5.393 s |

Evidence budgets were compared on the development set.

Error records can omit retrieval diagnostics, which
confounds some reported candidate-hit measurements.

Increasing the evidence budget improved source-page
coverage but did not consistently improve answers.

This motivated semantic reranking instead of simply
sending more passages to the generator.

Artifacts:

- evaluation/results/evidence-budget-comparison.json
- evaluation/results/evidence-k3.json
- evaluation/results/evidence-k5.json
- evaluation/results/evidence-k8.json

Detailed evaluation reports are retained locally.

## 8. Semantic Reranking Experiment

Model:

BAAI/bge-reranker-v2-m3

Settings:

- CPU execution.
- Maximum sequence length: 512.
- Batch size: 1.
- PyTorch threads: 4.
- Candidate budget: 10.
- Offline cached model weights.

Answerable experiment:

- 30 questions.
- 300 question-passage pairs.

Unsupported experiment:

- 10 questions.
- 100 question-passage pairs.

### 8.1 Retrieval Results

| Metric | Before reranking | After reranking |
|---|---:|---:|
| Hit@1 | 40.00% | 60.00% |
| Hit@3 | 70.00% | 83.33% |
| Hit@5 | 90.00% | 90.00% |
| Hit@10 | 96.67% | 96.67% |
| MRR@10 | 0.5883 | 0.7312 |

Rank changes across 30 answerable questions:

- Improved: 10.
- Worsened: 7.
- Unchanged: 13.

The reranker recovered six of eight previously
identified evidence selection failures.

However, reranking also displaced some previously
successful evidence.

The reranker improves ranking overall on this
development set, but not for every question.

### 8.2 Computational Cost

Answerable experiment:

- Scoring time: 125.747 seconds.
- Mean reranking time: 4.192 seconds per question.
- Mean scoring time: approximately 0.419 seconds per pair.
- Cached model loading: 5.635 seconds.
- Observed reranker process RSS: approximately 2.89 GB.

These observations are hardware-specific and do not
represent a complete end-to-end latency measurement.

Artifacts:

- evaluation/results/semantic-reranking-comparison.json
- data/processed/reranker-candidates.json
- data/processed/reranker-experiment.json
- data/processed/reranker-unsupported-candidates.json
- data/processed/reranked-evidence-all40.json

Processed experiment data remains local.

## 9. Numerical Grounding Research

### 9.1 Identified Problem

A numerical value appearing in retrieved evidence
does not necessarily mean that it answers the question.

Example:

- Reading proficiency: 8%.
- Mathematics proficiency: 10%.

An answer of 10% to a reading question is incorrect
even though 10% appears in the source.

The original numerical validation could accept
incorrect attribute-value associations.

### 9.2 Implemented Modules

- src/question_intent.py
- src/numeric_grounding.py
- tests/test_numeric_grounding.py

Question intent detection distinguishes:

- Descriptive questions.
- Single numerical questions.
- Multiple-value questions.
- Range questions.

The experimental attribute-aware grounding module
currently focuses on reading and mathematics percentages.

It supports selected cases involving:

- Khmer and Arabic digits.
- Decimal percentages.
- Attribute-first evidence.
- Value-first evidence.
- Missing values.
- Reversed associations.
- Conflicting evidence.
- Explicit year constraints.
- Selected negation patterns.

### 9.3 Regression Results

- Numerical grounding unit tests: 18/18 passed.
- Targeted integration tests were also successful.

Unit tests measure specified implementation behavior.

They do not establish general numerical accuracy.

### 9.4 Remaining Limitations

The current module does not provide comprehensive
numerical reasoning across arbitrary policy indicators.

Population, units, measurement definitions,
table structure and complex relationships require
further investigation.

No benchmark-specific numerical answers should
be hardcoded into the production system.

## 10. Historical End-to-End Results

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

R02 recovered report:

- Questions: 40.
- Candidate page hit: 29/30.
- Selected evidence page hit: 25/30.
- Citation page hit: 16/30.
- Correct abstention: 5/10.
- False abstention: 7/30.
- Numerical reference match: 2/13.
- Mean generation latency: 3.91 seconds.
- Mean precomputed reranking latency: 4.37 seconds.
- Total generation evaluation: 156.479 seconds.

R03 recovered report:

- Questions: 40.
- Candidate page hit: 29/30.
- Selected evidence page hit: 25/30.
- Citation page hit: 14/30.
- Correct abstention: 7/10.
- False abstention: 10/30.
- Numerical reference match: 2/13.
- Mean generation latency: 3.132 seconds.
- Mean precomputed reranking latency: 4.37 seconds.
- Total generation evaluation: 125.401 seconds.

R02 and R03 report integrity was verified.

Both contain 40 unique question identifiers.

Precomputed evaluation timings exclude some live
retrieval and model-loading costs.

## 11. Changed Answer Analysis

R02 versus recovered R03:

- Changed records: 10.
- Unchanged records: 30.

| Question | Observed change |
|---|---|
| Q001 | Incorrect percentage to abstention |
| Q002 | Incorrect association to abstention |
| Q003 | Incomplete answer to complete answer |
| Q004 | Correct answer maintained |
| Q005 | Incorrect percentage to abstention |
| Q008 | Correct core answer maintained |
| Q009 | Correct core answer maintained |
| Q028 | Incorrect answer remained incorrect |
| Q033 | Unsupported answer to abstention |
| Q034 | Unsupported answer to abstention |

Interpretation:

- R03 reduces some misleading numerical responses.
- R03 improves one multiple-value answer.
- R03 improves unsupported-question abstention.
- R03 also increases false abstention.
- Numerical reference matching does not improve.
- Citation page hit decreases relative to R02.

The observed changes cannot all be attributed
causally to the new grounding module.

Model variability, prompting and retry behavior
may also contribute.

## 12. Preliminary Manual Assessment

Historical reference-based grading:

| Category | R01 | R02 | R03 |
|---|---:|---:|---:|
| Correct answerable | 10 | 12 | 13 |
| Partially correct | 1 | 3 | 2 |
| Incorrect | 7 | 8 | 5 |
| False abstentions | 9 | 7 | 10 |
| Inference errors | 3 | 0 | 0 |
| Correct unsupported abstentions | 6 | 5 | 7 |
| Strict overall success | 40% | 42.5% | 50% |
| Partial-credit score | 41.25% | 46.25% | 52.5% |

Strict overall success:

(Correct answerable responses + correct unsupported
abstentions) / total questions.

Partial-credit score assigns 0.5 to a partially
correct answerable response.

These results are provisional.

They require independent source verification and
consistent per-question grading before being used
as final research claims.

## 13. Runtime Integration Evidence

### Semantic Worker

A Windows subprocess encoding problem was resolved
using explicit Python UTF-8 mode.

Verified two-passage example:

- Correct reading passage score: 0.872450.
- Incorrect mathematics passage score: 0.003871.
- Remaining subprocesses: 0.

Controller smoke-test timing:

- Model loading: 6.186 seconds.
- Scoring: 0.588 seconds.
- Total execution: 19.023 seconds.

The subprocess strategy releases its process memory
on termination, but full-system peak memory and
concurrent-request safety remain unverified.

### Live R03 CLI

The full corpus of 3221 passages was loaded.

PISA-D question:

- Reading: 8%.
- Mathematics: 10%.

The generated answer matched the retrieved text.

Citation:

- Teacher Policy Action Plan.
- PDF page 8.
- teacher-policy-action-plan-p0008-c002.

Pipeline attempts: 1.

### Native Streamlit Comparison

Same PISA-D question:

| Configuration | Result | Latency | Citations |
|---|---|---:|---:|
| R01 | Abstained | 18.0 s | 0 |
| R03 | Both requested values returned | 41.2 s | 1 |

This is a single-question demonstration.

It is not a statistically representative comparison.

### Docker Build

- Enhanced Linux image build: PASS.
- Build duration: 235.1 seconds.
- CPU-only PyTorch installation: PASS.
- Enhanced dependency installation: PASS.
- Enhanced Docker runtime: PENDING.

## 14. Research Integrity Notes

A generation retry-control indentation defect was
identified and corrected after the historical
R02 and R03 evaluations.

Therefore:

- Preserve historical reports.
- Do not silently replace historical results.
- Do not present them as measurements of the
  latest corrected implementation.
- Establish a corrected baseline before R04 comparison.
- Record code versions and evaluation configurations.
- Separate development from held-out evaluation.

The latest corrected implementation has passed
18 numerical grounding regression tests and
a targeted live pipeline smoke test.

Corrected generation retry behavior has not yet
been directly regression-tested.

## 15. Major Research Finding

The expected source page appears among the
top ten candidates for 29 of 30 answerable questions.

However, citation quality and answer reliability
remain substantially lower.

This suggests that increasing retrieval quality
alone is insufficient.

The major remaining bottlenecks may involve:

- OCR extraction quality.
- Fragmented evidence.
- Context construction.
- Table interpretation.
- Numerical attribute association.
- Generation capability.
- Answer verification.
- Benchmark reference quality.

Oracle evidence experiments are required to
distinguish these potential causes.

## 16. Next Research Protocol

### Phase 10 - Verify Benchmark Sources

For every development question, record:

- Question identifier.
- Exact question.
- Expected answer.
- Original document.
- PDF page.
- Verified source evidence.
- Numerical values and units.
- Answerability status.
- Ambiguity status.
- Verification notes.

Preserve the original benchmark and version
any corrected benchmark separately.

### Phase 11 - Oracle Evidence Evaluation

Compare controlled conditions:

A. Normal retrieved evidence.

B. Manually selected raw OCR evidence.

C. Manually verified source evidence.

D. Verified evidence with alternative context
   construction, where justified.

Record generation before and after verification.

Classify failures according to:

- Source extraction.
- Retrieval.
- Evidence selection.
- Context construction.
- Generation.
- Numerical grounding.
- Verification.
- Benchmark ambiguity.

### R04 Acceptance

A proposed change should be accepted only when:

- The hypothesis is explicit.
- Evaluation conditions are controlled.
- Improvement is measurable.
- Regressions are documented.
- Resource costs are acceptable.
- Existing configurations remain reproducible.
- No held-out benchmark answers are used for tuning.

## 17. Reproducibility References

Repository:

https://github.com/reaksaitc/Hybrid-RAG-KH-documents

Working branch:

reaksa

Historical checkpoints:

- rag-eval-v1: local historical tag.
- midterm-baseline-v1: published baseline checkpoint.
- R03 stable checkpoint: pending.

Important implementation files:

- src/ingest.py
- src/quality.py
- src/chunk.py
- src/retrieve.py
- src/rerank.py
- src/question_intent.py
- src/numeric_grounding.py
- src/context_filter.py
- src/answer.py
- src/verify.py
- src/semantic_worker.py
- src/semantic_rerank.py
- src/pipeline.py
- app.py

Evaluation files:

- evaluation/full_corpus.py
- evaluation/reranked_corpus.py
- evaluation/enhanced_corpus.py

Keep raw source-containing evaluation reports local.

Publish aggregate research evidence and code only
after reviewing applicable source permissions.

## 18. Current Research Conclusion

The project demonstrates measurable development-set
improvements in evidence ranking and selected
answer-grounding behavior.

R03 is a functional enhanced research prototype.

It is not yet a validated production system.

The next research stage must prioritize source
verification, controlled oracle experiments,
answer reliability and independent evaluation.

## 19. Enhanced Docker Oracle Diagnostic

Date: 2027-01-01

Enhanced Docker image build and service startup passed.

The R03 pipeline successfully loaded all 3221 passages
and selected the expected source page for the PISA-D
multiple-value question.

However, the Docker pipeline abstained.

### Controlled Evidence Diagnostic

Correct source passage:

teacher-policy-action-plan-p0008-c002

The source was manually selected from the existing OCR
corpus, bypassing retrieval and semantic reranking.

Generation still abstained before the final verifier.

### Context and Validation Checks

- Question intent: multiple_values.
- Correct source sentence similarity: 0.414083.
- Alternative 2021 sentence similarity: 0.234166.
- Context filtering preserved the requested 2019 values.
- Standard numerical validation accepted a known-correct answer.
- Enhanced attribute validation accepted a known-correct answer.

### Raw Generation Trace

Attempt 1:

- Generated requested values of 8% and 10%.
- Introduced an unsupported additional value of 80%.
- Standard numerical validation rejected the response.

Attempt 2:

- Generated the reading percentage of 8%.
- Omitted the mathematics percentage of 10%.
- Standard numerical validation passed.
- Enhanced attribute validation rejected the incomplete response.

Final result:

- Abstained.
- Zero citations.
- Final grounding verifier not executed.

### Conclusion

For this diagnostic question, the observed failure occurred
during answer generation.

The numerical validators correctly rejected the generated
responses according to their implemented rules.

This does not establish that the generator is the dominant
failure cause across the entire benchmark.

The result supports further investigation of:

- Numerical prompt design.
- Structured numerical evidence extraction.
- Deterministic answer construction for supported facts.
- Controlled generator comparisons.

Do not weaken validation merely to increase answer coverage.

Enhanced Docker inference infrastructure is functional,
but the targeted answer-correctness acceptance test failed.

## Phase 10 - Source and Benchmark Review Findings

Development benchmark V2 contains 40 questions.

Thirty answerable references were reviewed against original
PDF pages. Ten unsupported labels remain provisional.

Eight questions received explicit document scope.
Five budget references received monetary units and
normalized numerical values.

Important research findings:

1. OCR corrupted the PISA-D assessment name.
2. Correct numerical values can survive OCR entity corruption.
3. Inclusive Education budget table spans PDF pages 28 and 29.
4. The monetary unit appears on page 28.
5. Page-isolated chunking risks losing table header context.
6. Unsupported keyword screening returned zero exact matches.
7. Zero matches do not establish exhaustive absence.

V2 structural validation passed.

Historical R01-R03 results remain associated with the
original benchmark and must not be relabeled as V2 results.

The revised benchmark is for development experiments,
not independent final evaluation.

## Phase 11 Continuity Checkpoint - PCC-02

Recorded: 2027-01-01T17:46:06.200286+00:00
Base commit: 91a20b36e52f07af6fcb68a39a9dc93f258be86e

### Phase 11 experimental protocol

Compare E01 normal R03 retrieval, E02 raw OCR oracle and
E03 source-corrected oracle using the same Qwen2.5:3B model
and controlled generation and verification settings.

All three primary comparison arms use the same 30 answerable
development V2 questions. Unsupported questions require a
separate evaluation protocol.

Record selected and filtered evidence, raw generation,
parsed answers, validation decisions, retry reasons,
pre-verifier and post-verifier answers, errors and latency.

### Oracle evidence preparation

Corpus: 3221 passages from 377 original PDF pages,
with 321 indexed pages.

Candidate evidence: 50 passages across five PDF pages.

E02:
- 30 question records.
- 20 unique original passages.
- 32 passage assignments.
- Nine records with annotated evidence issues.
- Original OCR unchanged.

E03:
- 30 question records.
- 18 unique source-corrected passages.
- 30 passage assignments.
- Five original PDF pages reviewed.
- Reconstructed table rows and restored monetary units.

E03 is a targeted source-correction dataset, not a certified
verbatim transcription.

### Evidence quality findings

- PISA-D assessment abbreviation corrupted by OCR.
- Q025 budget row fragmented across two chunks.
- Q026 amount corrupted: expected 2494 million KHR.
- Q027 OCR contains 50 instead of expected 450 million KHR.
- Q028 digits preserved but monetary unit missing.
- Q029 OCR contains 60 instead of expected 860 million KHR.
- Q029 also contains a distracting total budget value.
- Monetary header on PDF page 28 is not retained in usable
  form in the indexed candidate passages.
- Page 29 OCR confidence of 81 does not guarantee accuracy.

### P11-D01 diagnostics

Optional keyword-only diagnostics parameter added to generate().
Return contract remains (answer, sources).
38 local tests passed, including 20 new diagnostic tests.
Mocked behavior verification does not establish live accuracy.

### P11-D02 numerical evaluator

File: evaluation/unit_aware.py

Supports Khmer and Arabic digits, Decimal arithmetic,
percentage units, KHR and million KHR conversion,
format ambiguity, missing units and conflicting quantities.

Public interface:
evaluate_numeric_answer(answer, reference,
                        monetary_dot_thousands=False)

Use an explicit, predeclared formatting convention.
Never resolve ambiguous values by matching the reference.

Reference-format smoke checks:
- 10 supported scalar comparisons.
- 2 unsupported numerical multi-value comparisons.
- 28 not-applicable records.

These are parsing checks, not model accuracy results.

Local tests: 81/81 passed.

Numerical correctness does not establish semantic correctness,
year association, population association or entailment.

### Experimental limitations

- Development benchmark is not independent held-out data.
- Ten unsupported labels remain provisional.
- Historical R01-R03 metrics precede some implementation and
  benchmark corrections.
- E02 and E03 differ in evidence length and composition.
- E03 combines OCR correction and context reconstruction.
- Oracle performance is not yet measured.
- Enhanced Docker infrastructure works but its targeted
  numerical answer-correctness test failed.
- No final generator or R04 configuration has been selected.

### Future comparative research

Proposed E04: stronger model with the same E03 evidence.
Proposed E05: commercial document assistant with original PDFs.

These comparisons may distinguish generator capability from
broader end-to-end system performance. They are not yet
approved or executed. Provider-specific processing,
settings and reproducibility limitations must be documented.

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

### Phase 11 research findings

Automatic retrieval returned 19/30 answers.
Each oracle configuration returned 15/30 answers.

Expected document matches:
- E01: 13/30.
- E02: 15/30.
- E03: 15/30.

Expected page matches:
- E01: 11/30.
- E02: 15/30.
- E03: 15/30.

Mean measured processing times:
- E01: 36.65 seconds.
- E02: 2.06 seconds.
- E03: 2.10 seconds.

E01 mean reranking time: 25.19 seconds.
Reranking accounted for approximately 68.7% of E01 latency.

### Interpretation

- Oracle evidence improved approved strict semantic accuracy.
- Corrected OCR showed no net aggregate semantic improvement
  over raw OCR oracle evidence in this experiment.
- This does not establish that OCR correction is ineffective.
- Retrieval is not the only bottleneck.
- Monetary filtering can reject relevant evidence before inference.
- Incorrect document scope can produce unrelated numerical answers.
- Generator outputs exhibit attribute confusion, question repetition,
  incomplete answers and inconsistent JSON fields and types.
- Final verification requires additional validation.
- Citation location matches do not establish citation entailment.
- Oracle configurations bypass retrieval and are diagnostic controls,
  not deployable end-to-end alternatives.

### Infrastructure repair

Pilot-v1 had three E01 model unloading errors.
P11-F01 added bounded polling with a 0.5-second interval
and a 30-second polling budget.
Pilot-v2 and full-v1 completed without technical errors.
Permanent elimination of intermittent errors is not established.

### Research artifact fingerprints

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

Raw reports under data/processed are Git-ignored local artifacts.
Their fingerprints do not constitute remote backups.
Preserve separate copies for research reproducibility.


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

### Controlled monetary experiments

The same five frozen development questions were used in
each experiment: independent-025 through independent-029.

Each report contains 15 records:
five each for E01, E02 and E03.

- E01: Production hybrid retrieval and reranking.
- E02: Manually selected raw OCR oracle evidence.
- E03: Source-corrected oracle evidence.

These are controlled development experiments, not independent
held-out evaluations.

### Comparative numerical results

| Task | E01 correct | E02 correct | E03 correct | E03 abstentions |
|---|---:|---:|---:|---:|
| P12-01 | 0/5 | 0/5 | 0/5 | 5/5 |
| P12-08 | 0/5 | 0/5 | 1/5 | 4/5 |
| P12-03 | 0/5 | 0/5 | 0/5 | 5/5 |
| P12-04 | 0/5 | 0/5 | 5/5 | 0/5 |

All four reports completed 15/15 records.
Combined: 60/60 records, zero technical errors.

### P12-01: Monetary eligibility

Document-aware year filtering distinguished publication
periods from observation years. Corrected E03 monetary
passages became eligible, but no final monetary answers
were returned in the controlled experiment.

### P12-08: Context preservation

The original similarity filter retained only the repeated
heading in five E03 monetary passages.

The five complete passage texts contained 1037 characters.
The earlier filtered texts contained 250 characters.
Approximately 75.89 percent of context was removed.

P12-08 preserved complete eligible monetary passages.
The live E03 experiment produced one correct answer.

All five first-attempt raw E03 responses contained the
expected monetary amount, but four failed standard
numerical validation.

### P12-03: Structured responses

Strict Boolean parsing, monetary prompt instructions and
currency/magnitude format checks were introduced.

Live E03 accuracy regressed from 1/5 to 0/5.
All five questions received complete monetary context
and single-value monetary instructions.

All five first-attempt raw responses again contained
the expected monetary amount.

Ten generation attempts were rejected:

- Unsupported numerical tokens: 4.
- Boolean false: 3.
- Invalid Boolean type: 3.

No final verifier was reached.
Duplicate answerable keys were observed in Q025.
Python's default decoder retained the last value.

Retain strict validation safeguards.
Do not attribute the regression to a single modification:
the experiment combined parser, formatting and prompt changes.

### P12-04: Deterministic monetary extraction

The extractor is restricted to explicitly supported
single-strategy estimated-budget questions.

It requires document identity, strategy association,
an explicit budget label, supported amount and monetary unit.
It preserves source quantity tokens and original provenance.

Ambiguous, conflicting or unsupported evidence returns None,
preserving the existing LLM fallback.

An independent probe found multiline range/alternate
false acceptance. The corrective tail-validation implementation
resolved the original five-case probe from 3/5 to 5/5.

### Verified P12-04 E03 results

| Question | Strategy | Amount (million KHR) | Internal validation | Final verifier |
|---|---:|---:|---|---|
| independent-025 | 4 | 1410 | PASS | PASS |
| independent-026 | 5 | 2494 | PASS | PASS |
| independent-027 | 6 | 450 | PASS | PASS |
| independent-028 | 7 | 5758 | PASS | PASS |
| independent-029 | 9 | 860 | PASS | PASS |

All five records used extract_strategy_budget.
All five recorded zero generation attempts.
All five passed standard numerical validation.
All five passed live final verification.
Enhanced percentage grounding was outside supported scope.
All five matched the expected document and page metadata.
The verifier remained enabled; this is not an LLM-free pipeline.

### E03 latency comparison

| Task | Mean generation (s) | Mean total (s) |
|---|---:|---:|
| P12-01 | 2.10235836 | 2.10278782 |
| P12-08 | 3.10750704 | 3.14714066 |
| P12-03 | 3.57858240 | 3.57905244 |
| P12-04 | 0.00437548 | 1.05600526 |

Compared with P12-03:

- Generation-stage speedup: approximately 818 times.
- Generation-stage reduction: approximately 99.88 percent.
- Mean total latency reduction: approximately 70.50 percent.

The generation-stage speedup is not an end-to-end speedup.

P12-04 mean final verification: 1.05067902 seconds.
Median total latency: 0.19699740 seconds.

Q025 verification took 4.485874 seconds.
Model-loading overhead is a possible explanation, not confirmed.

### E01 remaining latency bottleneck

| Metric | P12-03 mean (s) | P12-04 mean (s) |
|---|---:|---:|
| Retrieval | 5.37074204 | 6.17471672 |
| Reranking | 20.19422596 | 30.51684918 |
| Total | 25.57137068 | 36.70033402 |

Reranking accounts for approximately 83.15 percent of
P12-04 E01 mean total latency.

The experiment does not establish that P12-04 caused
the E01 latency increase.

### Research limitations

- Only five corrected monetary development questions
  were evaluated in each configuration.
- E01 production numerical accuracy remains 0/5.
- E02 raw OCR numerical accuracy remains 0/5.
- E03 corrected oracle numerical accuracy is 5/5.
- Manual semantic assessment remains pending.
- Citation metadata matching does not independently
  establish complete semantic entailment.
- E03 manual source-correction provenance limitations remain.
- Deterministic extraction uses a restricted grammar.
- Unseen layouts and generalization remain untested.
- Nonmonetary live regression evaluation is still required.
- Software test success is not equivalent to model accuracy.

### Phase 12 experimental artifacts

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
