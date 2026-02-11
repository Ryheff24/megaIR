# Copilot Subagents + Spec Kit Quickstart

## 1) Install Spec Kit CLI (no `uv` required)

```bash
bash /Users/ryanheffernan/Documents/Buffalo/megaIR/scripts/install-spec-kit.sh
```

Then verify:

```bash
specify --help
```

If your shell says `command not found`, add user bin to PATH:

```bash
echo 'export PATH="$HOME/.local/bin:$PATH"' >> ~/.zshrc
source ~/.zshrc
```

## 2) Initialize Spec Kit in this repo

```bash
cd /Users/ryanheffernan/Documents/Buffalo/megaIR
specify init --here --ai copilot
```

## 3) Agent files now available

These were created under:
- `/Users/ryanheffernan/Documents/Buffalo/megaIR/.github/agents/coordinator.agent.md`
- `/Users/ryanheffernan/Documents/Buffalo/megaIR/.github/agents/planner.agent.md`
- `/Users/ryanheffernan/Documents/Buffalo/megaIR/.github/agents/impl-api.agent.md`
- `/Users/ryanheffernan/Documents/Buffalo/megaIR/.github/agents/impl-retrieval.agent.md`
- `/Users/ryanheffernan/Documents/Buffalo/megaIR/.github/agents/impl-worker.agent.md`
- `/Users/ryanheffernan/Documents/Buffalo/megaIR/.github/agents/impl-ui.agent.md`
- `/Users/ryanheffernan/Documents/Buffalo/megaIR/.github/agents/reviewer-api.agent.md`
- `/Users/ryanheffernan/Documents/Buffalo/megaIR/.github/agents/reviewer-retrieval.agent.md`
- `/Users/ryanheffernan/Documents/Buffalo/megaIR/.github/agents/reviewer-worker.agent.md`
- `/Users/ryanheffernan/Documents/Buffalo/megaIR/.github/agents/reviewer-ui.agent.md`
- `/Users/ryanheffernan/Documents/Buffalo/megaIR/.github/agents/tester-api.agent.md`
- `/Users/ryanheffernan/Documents/Buffalo/megaIR/.github/agents/tester-retrieval.agent.md`
- `/Users/ryanheffernan/Documents/Buffalo/megaIR/.github/agents/tester-worker.agent.md`
- `/Users/ryanheffernan/Documents/Buffalo/megaIR/.github/agents/tester-ui.agent.md`
- `/Users/ryanheffernan/Documents/Buffalo/megaIR/.github/agents/tester-final.agent.md`

## 4) Parallel implementation prompt

Use this in Copilot Chat:

```text
Use spec-kit outputs (`spec.md`, `plan.md`, `tasks.md`) as planning input only, then execute implementation via coordinator.
Use coordinator to deliver feature <X> fast.
Requirements:
1) planner splits tasks into file-disjoint slices.
2) Run impl-api, impl-retrieval, impl-worker, and impl-ui in parallel where ownership does not overlap.
3) Run reviewer-api, reviewer-retrieval, reviewer-worker, and reviewer-ui in parallel for their paired slices.
4) Run security-reviewer after slice reviews pass.
5) Run tester-api, tester-retrieval, tester-worker, and tester-ui in parallel for their paired slices.
6) Each implementer must include tests.
7) If any agent is blocked by missing dependencies, use dependencies-manager to run setup.
8) Run tester-final after all slice testers pass (`bash scripts/run-quality-gates.sh` and `IR_EVAL_SMOKE_FRONTEND_MODE=dev bash scripts/run-service-smoke.sh`).
9) Do not mark complete while any reviewer/tester has blockers.
```

## 5) Minimum quality gate (fast but strict)

Before merge, require:
1. All changed-path unit tests pass.
2. Interface/integration tests pass for touched endpoints.
3. At least one end-to-end smoke test passes for the changed workflow.
4. No skipped/flaky tests in touched paths.
