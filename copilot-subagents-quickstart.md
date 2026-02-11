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
- `/Users/ryanheffernan/Documents/Buffalo/megaIR/.github/agents/impl-ui.agent.md`
- `/Users/ryanheffernan/Documents/Buffalo/megaIR/.github/agents/tester.agent.md`

## 4) Parallel implementation prompt

Use this in Copilot Chat:

```text
Use coordinator to deliver feature <X> fast.
Requirements:
1) planner splits tasks into file-disjoint slices.
2) Run impl-api, impl-retrieval, and impl-ui in parallel where ownership does not overlap.
3) Each implementer must include tests.
4) tester runs validation and reports blockers only.
5) Do not mark complete while tests are failing.
```

## 5) Minimum quality gate (fast but strict)

Before merge, require:
1. All changed-path unit tests pass.
2. Interface/integration tests pass for touched endpoints.
3. At least one end-to-end smoke test passes for the changed workflow.
4. No skipped/flaky tests in touched paths.
