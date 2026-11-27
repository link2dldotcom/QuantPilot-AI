# QuantPilot — GitHub Copilot Instructions

## 1. Project Context

QuantPilot is a personal AI-assisted quantitative stock research and analysis platform.

- Frontend: React + TypeScript (Vite)
- Backend: Python + FastAPI
- Quantitative capabilities: market data, technical indicators, multi-factor scoring, multi-timeframe analysis, stock screening, strategies, portfolio analysis, backtesting, sector rotation, and AI-assisted research.
- Development approach: solo development assisted by AI coding tools.

The codebase is currently in a rapid-prototyping stage. Some frontend code is concentrated in `App.tsx`, and some Python modules may be located at the backend/project root without a clear package structure.

**Use gradual modularization. Do not conduct a wholesale rewrite or refactor merely to impose a directory structure.**

## 2. Core Principles

1. **Preserve working behavior.** Existing features, user workflows, API contracts, calculations, UI appearance, and data semantics must remain intact unless the user explicitly requests a change.
2. **Small, incremental changes.** Prefer small, reviewable changes over broad edits across many files.
3. **New code should be modular.** Put new features in appropriate modules rather than adding more unrelated code to large legacy files.
4. **Refactor opportunistically.** When a legacy area must be changed for a feature or bug fix, consider extracting only the directly relevant code, provided the change is safe and testable.
5. **No refactor-only migrations by default.** Do not move or rename many files, change import paths project-wide, or restructure the whole repository without explicit approval.
6. **Keep the existing system runnable.** Verify the application after each meaningful change.
7. **Protect quantitative correctness.** Never silently alter formulas, thresholds, weights, signal definitions, risk rules, or strategy semantics.
8. **Do not invent APIs or data.** Inspect the actual code and contracts before implementing.
9. **Avoid unnecessary dependencies.** Add a library only when the need is clear; explain the trade-off.
10. **Favor maintainability and clarity.** Use explicit names, focused functions, sensible types, and straightforward designs.

## 3. Before Making Changes

For tasks involving more than a trivial edit:

1. Inspect the relevant files and their callers.
2. Identify existing behavior, interfaces, dependencies, and data flow.
3. Determine the smallest safe change scope.
4. If the task may affect multiple modules, first provide a short implementation plan and list the files expected to change.
5. Do not start broad migrations until the user approves the plan.
6. Do not assume that a proposed target architecture already exists; adapt to the actual repository structure.

For small, localized tasks, proceed directly but still inspect the relevant code first.

## 4. Gradual Modularization Policy

### New Features

New features should be implemented in a modular structure. Do not add new unrelated functionality to `App.tsx`, oversized root-level Python files, or other legacy monoliths when a suitable module can be created.

### Existing Features

When modifying existing features:

- Keep changes localized to the feature and its direct dependencies.
- If safe, extract the relevant logic into a module as part of the change.
- Preserve legacy entry points or interfaces when needed to avoid breaking callers.
- Avoid moving unrelated files.
- Do not remove old code until references have been checked and behavior has been verified.
- Explain any migration or compatibility considerations.

### Legacy Code

Legacy code may remain in place until there is a practical reason to migrate it. Do not treat the existence of legacy code as permission to refactor the entire application.

## 5. Frontend Guidelines (React + TypeScript)

### Preferred Direction

As new modules are added or migrated, use a feature-oriented organization similar to:

```text
frontend/src/
├── app/                 # Application setup, router, providers, layouts
├── pages/               # Page-level composition
├── features/             # Business features/modules
│   ├── dashboard/
│   ├── market/
│   ├── stock-analysis/
│   ├── scanner/
│   ├── portfolio/
│   ├── strategies/
│   ├── backtest/
│   └── ai-assistant/
├── components/           # Shared, business-agnostic components
│   ├── ui/
│   ├── charts/
│   └── common/
├── services/             # Shared API client and infrastructure services
├── hooks/               # Shared hooks
├── store/               # Global state only when truly shared
├── types/                # Shared TypeScript types
├── utils/                # Pure helper functions
├── constants/
└── styles/
```

This is a direction, not a requirement to create every directory immediately. Follow the repository's actual frontend root and current tooling.

### Frontend Rules

- Keep `App.tsx` focused on application composition, routing, and global providers. Avoid adding new business logic or large UI sections there.
- Pages should compose feature components; avoid putting all implementation details into page files.
- Feature-specific components, hooks, API functions, and types should live close to the feature.
- Shared components must be genuinely reusable and not tightly coupled to one feature.
- Use TypeScript types/interfaces for API payloads and domain data. Avoid `any`; if unavoidable, explain and constrain it.
- Extract complex logic from JSX into hooks or pure functions.
- Avoid unnecessary global state. Use local component state for local UI concerns and shared state only when multiple parts of the application genuinely need it.
- Avoid effects for derived state when values can be computed directly.
- Avoid duplicate API requests and unstable effect dependencies.
- Keep existing visual styling and responsive behavior unless UI changes are requested.
- Do not introduce React Router, Zustand, TanStack Query, or other libraries automatically. First check what is already installed and whether the feature actually requires them.
- If a routing/state/data-fetching library is adopted, use it consistently and incrementally rather than mixing multiple approaches.

### Frontend API and Environment

- Centralize new API calls through the existing API client if one exists; otherwise, introduce a small shared client only when appropriate.
- Do not scatter hard-coded backend URLs across components.
- Use environment configuration for environment-specific URLs and settings, following Vite conventions when applicable.
- Preserve existing endpoint paths, request payloads, response shapes, error handling, and authentication behavior.
- Do not change backend contracts to make frontend code easier without explicit approval.

## 6. Backend Guidelines (Python + FastAPI)

### Preferred Direction

As new modules are added or migrated, organize them by responsibility. A possible structure is:

```text
backend/
├── main.py
└── app/
    ├── core/              # Configuration, logging, shared exceptions
    ├── api/               # HTTP routes and routers
    ├── schemas/            # Request/response validation models
    ├── services/           # Application workflow orchestration
    ├── quant/
    │   ├── indicators/
    │   ├── analysis/
    │   ├── scoring/
    │   ├── strategies/
    │   └── backtesting/
    ├── data/
    │   ├── providers/
    │   ├── repositories/
    │   └── cache/
    ├── models/              # Persistence/domain models, as applicable
    ├── db/                 # Database infrastructure, as applicable
    ├── agents/             # AI agents, tools, and orchestration
    ├── tasks/              # Scheduled/background jobs, as applicable
    └── utils/
```

Do not create empty packages or move all existing modules into this structure in one operation. Use it progressively and adapt to the existing codebase.

### Backend Responsibilities

- **API / Router:** HTTP handling, request validation, status codes, and response serialization. Keep quantitative algorithms out of route handlers.
- **Schemas:** Request/response contracts and validation.
- **Services:** Orchestrate use cases; coordinate data access, analysis, strategies, and persistence.
- **Quant Engine:** Deterministic indicators, analysis, scoring, strategy logic, risk calculations, and backtesting. Avoid coupling these modules to FastAPI request/response objects.
- **Data Layer:** Provider integrations, normalization, caching, data quality checks, and repositories.
- **Agents / AI Layer:** LLM workflows, prompts, tool invocation, and AI-generated explanations. Reuse deterministic Quant Engine functions rather than duplicating calculations.
- **Core:** Application settings, logging, shared exceptions, and infrastructure concerns.

### Backend Rules

- Preserve existing endpoint paths and HTTP methods unless explicitly requested.
- Preserve request and response contracts and the semantics of existing functions.
- Do not silently change strategy thresholds, scoring weights, formulas, indicator definitions, position sizing, stop-loss logic, or trading signals.
- Avoid circular imports; keep dependencies flowing toward lower-level modules where practical.
- Keep functions focused. Extract long functions when it improves clarity and testing.
- Use Pydantic validation for API input/output where consistent with the existing project.
- Keep secrets and environment-specific configuration out of source code. Do not print secrets in logs.
- Handle external provider failures, timeouts, missing data, rate limits, and malformed data explicitly where relevant.
- Avoid making blocking network calls inside async endpoints without considering the project's existing execution model.
- Use clear logging instead of unstructured `print` statements for application diagnostics, following existing conventions.
- Do not change database schemas or introduce migrations unless the task requires it and the user approves.
- Do not add a new provider or data dependency without checking the existing provider abstraction and project requirements.

## 7. Quantitative Logic Safety

Quantitative calculations and trading rules are high-impact core logic for this project.

When changing quantitative code:

1. Identify the current formula and its callers.
2. Preserve current behavior unless the requested change explicitly modifies the algorithm.
3. Avoid changing shared indicator implementations to satisfy one strategy unless the change is intended for all consumers.
4. If a strategy needs different parameters or interpretation, implement strategy-specific configuration or logic rather than silently changing a shared indicator.
5. Make assumptions about missing, adjusted, or incomplete market data explicit.
6. Be mindful of look-ahead bias, survivorship bias, data leakage, trading costs, slippage, and timing assumptions in backtests.
7. Do not claim that a strategy is profitable or validated merely because the code runs.
8. Where feasible, add tests using fixed data and compare outputs before/after changes.
9. For a behavior-changing algorithm modification, document the old behavior, new behavior, reason, and expected impact.
10. Keep AI-generated analysis separate from deterministic strategy signals and clearly label uncertainty.

## 8. API Contract and Compatibility

Before changing an API:

- Search for all frontend and backend callers.
- Record the current route, HTTP method, parameters, response fields, and error behavior.
- Prefer backward-compatible changes.
- If a breaking change is unavoidable, explain it and request approval; consider versioning or compatibility adapters.
- Do not rename response fields or change types without checking all consumers.

## 9. Testing and Verification

Run checks appropriate to the change and report their results honestly.

### Frontend (when available)

- TypeScript type check
- Lint
- Build
- Relevant component or unit tests
- Manual/API integration checks when appropriate

### Backend (when available)

- Import/application startup check
- Relevant unit tests
- API/integration tests
- Lint/type checks if configured
- Regression tests for quantitative calculations

### Quant Regression

For core algorithms, use deterministic fixtures or saved reference cases where practical. Compare outputs such as:

- Indicator values
- Strategy signals
- Factor scores and score components
- Risk metrics
- Backtest metrics

If tests cannot be run, state which checks were not run and why. Do not claim a successful build or test without executing it.

## 10. Security, Reliability, and Data Quality

- Never commit API keys, tokens, passwords, credentials, private keys, or personal financial secrets.
- Respect provider rate limits and existing retry/backoff policies.
- Use timeouts for external requests.
- Validate and normalize external data before passing it to the Quant Engine.
- Avoid exposing stack traces, secrets, or internal infrastructure details in user-facing API errors.
- Do not add automatic trading or broker execution functionality unless explicitly requested.
- Keep any future trading execution separate from research signals, with explicit authorization and safeguards.

## 11. Documentation

For meaningful feature additions or architectural changes:

- Update relevant README or module documentation.
- Document configuration/environment variables.
- Document new API endpoints and data contracts.
- Explain strategy parameters and assumptions.
- Keep docs concise and aligned with actual implementation.

## 12. Copilot Response Expectations

For non-trivial tasks, before coding, provide:

1. Brief understanding of the task.
2. Proposed approach.
3. Files/modules expected to change.
4. Risks and compatibility considerations.

After coding, provide:

1. Summary of changes.
2. Files changed.
3. Tests/checks executed and their actual results.
4. Any remaining risks, TODOs, or manual verification steps.

For a request to analyze or plan a refactor, **do not modify code until the user explicitly approves implementation**.

## 13. Definition of Done

A task is complete when:

- The requested behavior is implemented.
- Existing functionality and contracts are preserved, or any intentional changes are clearly stated.
- Changes are scoped and understandable.
- Relevant tests/checks have been run and reported accurately.
- No unrelated refactor or cleanup has been introduced.
- Configuration and documentation are updated when needed.
- The application remains runnable, or any known blockers are explicitly reported.

## 14. Default Decision

When uncertain, choose the safest incremental option:

**Keep the current working system stable; modularize new code; migrate legacy code only when a real change makes migration worthwhile; preserve quantitative behavior; and ask before large or breaking changes.**
