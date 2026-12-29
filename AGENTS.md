# yamelias: rules for every change

Read this before coding. It applies to people and agents.

**Intent, bottom to top:** steps → their own CLI → YAML → visual workflow editor (on hold).

1. Each step works alone from its own CLI, without a pipeline YAML and without needing other steps. *(test: only `cli/main.py` may use the YAML runner; steps are being converted one at a time)*
2. CLI and YAML share the same settings classes and step code. Neither wraps the other. *(judgement)*
3. The CLI is easy for agents: JSON output, clear errors, discoverable options, a check-only mode. *(test for the steps listed in `tests/unit/test_cli_contract.py`; add each converted step)*
4. The YAML is easy for agents and readable for people. Reuse syntax from Ansible, Docker Compose or GitHub Actions when it fits; use our own names when it doesn't. *(judgement)*
5. `core` imports no other package. Steps, `report` and `colab` import only `core`. Nothing imports `cli`. *(test)*
6. No new function over 100 lines, and no long function grows. *(test)*
7. Known exceptions live in `tests/architecture_baseline.txt`, which only shrinks. *(test)*
8. Never weaken a test, lint rule or guardrail to make a change pass: ask the owner. *(owner reviews every change to guardrail files)*
9. Every bug fix brings a test that failed before it. Every audit finding a machine can check becomes a test. *(judgement)*
10. Keep changes small and in scope. Add a dependency only when it clearly pays off, and check it is safe. *(judgement)*
11. Never commit `data/`, secrets or personal pipelines. *(`.gitignore`, judgement)*

**Check everything:** `sh .githooks/pre-commit`. **Run it on every commit:** `git config core.hooksPath .githooks`.

**Guardrail files:** `AGENTS.md`, `CLAUDE.md`, `.githooks/`, `.github/`, `[tool.ruff]` in `pyproject.toml`, `tests/unit/test_architecture.py`, `tests/unit/test_cli_contract.py`, `tests/architecture_baseline.txt`.
