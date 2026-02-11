# Spec Kit Phase 1 Plan (IR Eval Lab v5.2)

## Phase Goal
Ship a production-usable **Phase 1a end-to-end evaluation loop** on top of the v5.2 architecture:
- Local stack (FastAPI + React + Elasticsearch + Qdrant + Redis + Postgres)
- CCR GPU worker (`/embed`, `/embed/corpus`, `/rerank`, `/health`, `/models`, `/unload`)
- Single-index + RRF retrieval, evaluation metrics, and repeatable experiment runs

Phase 1b (ColBERT/SPLADE) is deferred and only started if Phase 1a exit criteria are met.

## Scope
### In Scope (Phase 1)
- End-to-end query and corpus embedding flow (local -> tunnel -> CCR -> results)
- Reranking by `doc_id` via docstore-backed worker path
- Hybrid retrieval (BM25 + dense + RRF)
- Evaluation run orchestration and reporting
- Hardening fixes required for correctness and operability (see Quality Gates)
- CI test suites for unit/interface/integration/e2e + targeted performance checks

### Out of Scope (Phase 1)
- ColBERT and SPLADE production rollout
- Multi-backend expansion beyond Elasticsearch + Qdrant + in-process baseline
- BEIR automation, judgment UI, pipeline builder UI, LaTeX export

## Spec Kit Deliverables
1. `spec.md`: functional scope, API contracts, invariants, acceptance criteria
2. `design.md`: architecture slices, data flow, failure handling, storage semantics
3. `tasks.md`: implementation backlog with owners and sequencing
4. `test-plan.md`: mapping requirements to tests and launch gates
5. `runbook.md`: ops procedures (tunnel, worker lifecycle, recovery, troubleshooting)

## Workstreams
### WS1: API/Contract Finalization
- Freeze Phase 1 endpoint contracts (`/embed`, `/embed/corpus`, `/embed/corpus/status/:id`, `/rerank`, `/health`, `/models`, `/unload`)
- Lock request/response schemas and error taxonomy (4xx fail-fast vs 5xx retryable)
- Define auth policy exception clearly (`/health` public or authenticated, explicitly documented)

Output: approved API contract section in `spec.md`.

### WS2: Worker Correctness + Persistence Safety
- Ensure shard flush writes are atomic and non-colliding
- Enforce precision policy parity for `/embed` and `/embed/corpus` (float16 only unless explicitly expanded)
- Validate lower bounds (`batch_size >= 1`, `checkpoint_every >= 1`)
- Guarantee no line-loss semantics for corpus resume/drain behavior
- Enforce path sandboxing under allowed roots

Output: hardened worker behavior documented and validated in `design.md` + tests.

### WS3: Backend/HPC Client Reliability
- Implement status-code classification with fail-fast handling for deterministic client/validation errors and retries for transient infra/server errors
- Prevent unnecessary SSH fallback for non-retryable failures
- Preserve idempotency and request traceability in backend task orchestration

Output: reliable backend client behavior and clear retry policy in `runbook.md`.

### WS4: Retrieval + Evaluation Loop
- Wire BM25 + dense retrieval + RRF into experiment runner
- Implement metric outputs: nDCG@1/5/10/100, MRR@10, Recall@10/100/1000, Precision@1/5/10, MAP
- Produce one canonical experiment report format (JSON + human-readable summary)

Output: repeatable eval pipeline and baseline report template.

### WS5: Frontend Eval UI (Phase 1 Surface)
- Run creation (dataset + retrieval strategy + models + top-k)
- Run status and artifact visibility
- Metrics dashboard for baseline comparisons

Output: Phase 1 operator workflow in UI without requiring manual file inspection.

### WS6: CI, Tests, and Launch Readiness
- Maintain broad suite coverage plus targeted hardening tests
- Add embedding quality regression checks (fixed query/doc set)
- Validate end-to-end run on representative dataset slice
- Define go/no-go checklist and rollback plan

Output: release gate package in `test-plan.md` and `runbook.md`.

## Execution Guardrails (Mandatory)
1. Dependency and model guardrail:
- Slice implementation and slice tests must run in local/dev mode without downloading large production model weights.
- Use local mocks/stubs for HPC/model-dependent paths during slice validation.
- If a test requires external model/HPC assets, record it as an external blocker with owner and mitigation; do not treat it as a pass.

2. Reviewer and tester sequencing guardrail:
- Every slice must pass paired code review and paired tester checks before it is considered complete.
- Security review is required on the combined change set before final integration testing.
- Final integration tester must boot services together and validate backend endpoints directly and through frontend proxy.

3. Dependency operations guardrail:
- Only the dependency handler is allowed to perform install/bootstrap actions.
- Implementers and testers may run only build/lint/test/smoke commands relevant to their slice.

4. Evidence guardrail:
- Each slice must produce command-level evidence: checks run, failures, fixes applied, and final pass state.
- Missing suites or unavailable external systems must be explicitly logged as coverage gaps or external blockers.

## Slice Definition Of Done (DoD)
1. Required for each slice:
- Implementation changes complete within owned files.
- Tests added/updated for behavior changes in that slice.
- Paired code reviewer has no unresolved blockers.
- Paired tester has no unresolved blockers.

2. Required before Phase 1a completion:
- Security reviewer has no unresolved blockers on the full change set.
- Final tester passes quality gates and service smoke checks.
- Service smoke includes endpoint checks across backend-direct and frontend-proxy paths.

3. Any open blocker policy:
- No slice can be marked complete while a `P0` or `P1` blocker remains unresolved.
- `P2` items must be either fixed or converted to explicit follow-up tasks with owner and due phase.

## Suggested Timeline (4 Weeks)
### Week 1: Spec Freeze + Risk Burn-down
- Finalize `spec.md`, `design.md`, and API/error taxonomy
- Start critical correctness fixes in worker + backend client

### Week 2: Core Implementation Complete
- Close WS2 and WS3 functional work
- Complete retrieval + evaluation integration (WS4)

### Week 3: UI + Full Test Matrix
- Deliver WS5 UI functionality
- Expand CI and hardening tests (WS6)
- Run first full end-to-end benchmark pass

### Week 4: Stabilization + Launch Decision
- Fix regressions from benchmark and soak runs
- Complete runbook and incident procedures
- Execute go/no-go review against exit criteria

## Quality Gates (Must Pass Before Phase 1 Exit)
1. End-to-end run succeeds from UI trigger to metrics artifact output without manual intervention
2. No known P0/P1 correctness issues remain in corpus embed/rerank critical path
3. Deterministic error handling: client errors fail fast, transient errors retry, no misleading fallback behavior
4. Resume/drain behavior shows zero document loss in forced interruption tests
5. CI green on unit/interface/integration/e2e suites
6. Performance baseline captured (latency percentiles + throughput for embed/rerank/eval loop)

## Phase 1 Exit Criteria
- All in-scope deliverables published and approved
- Baseline metrics reproducible across two consecutive runs
- Operational runbook validated by a dry-run incident drill
- Team sign-off on production usability for Phase 1a

## Retroactive Gate Application (No Restart Required)
Use this when implementation is already in progress or reported as "done."

1. Freeze and inventory:
- Freeze new feature additions.
- Map all changed files to slices (API, retrieval, UI, shared/cross-slice).

2. Run gates retroactively on current state:
- Run slice code reviews per ownership.
- Run security review on full diff.
- Run slice testers and dependency setup handler as needed.
- Run final integration tester (quality gates + service smoke).

3. Triage outcomes without restarting:
- Convert each blocker into a remediation task tied to the same slice.
- Re-run only the impacted reviewer/tester gates after each remediation.

4. Declare completion:
- Mark Phase 1a complete only after all mandatory guardrails and DoD checks are satisfied.

## Risks and Mitigations
- Worker lifecycle race conditions -> add explicit concurrency guards, drain tests, and load/unload safety checks
- Storage/path misuse -> enforce root sandboxing and strict validation
- Resource pressure on local stack -> pin service memory budgets and monitor p95 latency during load
- Contract drift across backend/worker/UI -> single contract source and schema tests in CI
