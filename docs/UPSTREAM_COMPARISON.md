# Comparison: rkbadhan/recursive-language-model vs alexzhang13/rlm (main)

**Date**: 2026-02-26
**Upstream**: https://github.com/alexzhang13/rlm/tree/main

## Summary

The two repositories have **no common git ancestor** -- they were developed independently. The upstream `alexzhang13/rlm` repository is significantly more mature, containing ~13,000 lines of Python (vs ~6,300 in this repo), 185 files changed in the diff with +33,040 / -9,325 lines.

| Dimension | This Repo (rkbadhan) | Upstream (alexzhang13/rlm) |
|-----------|---------------------|---------------------------|
| Python LoC | ~6,300 | ~13,000 |
| LLM Backends | OpenAI only | 9 backends (OpenAI, Anthropic, Gemini, LiteLLM, Portkey, OpenRouter, Vercel, vLLM, Azure OpenAI) |
| Execution Environments | None (local only) | 6 environments (local, Docker, Modal, Prime, Daytona, E2B) |
| Recursion Depth | No actual recursion | Full depth>1 recursive subcalls with limits |
| Package Distribution | Not packaged | PyPI (`rlms` v0.1.1) |
| CI/CD | None | GitHub Actions (style, test, docs, publish) |
| Test Files | 4 test files | 16+ test files |
| Docs | 5 internal review docs | Full Next.js docs site + architecture docs |
| Visualizer | None | Full Next.js trajectory visualizer |

---

## Architecture Differences

### 1. Package Structure

**This repo** has a flat structure:
```
rlm/
  __init__.py          # exports RLM from rlm.rlm
  rlm.py               # abstract base class
  repl.py              # single REPL implementation
  rlm_repl.py          # REPL runner
  logger/              # repl_logger.py, root_logger.py
  utils/               # llm.py, utils.py, prompts.py
```

**Upstream** has a modular architecture:
```
rlm/
  __init__.py          # exports RLM + custom exceptions
  core/                # rlm.py (concrete), types.py, lm_handler.py, comms_utils.py
  clients/             # 9 backend clients (openai, anthropic, gemini, etc.)
  environments/        # 6 execution environments (local, docker, modal, etc.)
  logger/              # rlm_logger.py, verbose.py
  utils/               # prompts.py, parsing.py, token_utils.py, exceptions.py, rlm_utils.py
```

### 2. Core RLM Class

- **This repo**: `rlm/rlm.py` is an abstract base class (ABC) with no concrete implementation.
- **Upstream**: `rlm/core/rlm.py` is a fully concrete class with extensive configuration: backend selection, environment selection, depth control, budget/timeout/token limits, custom tools, context compaction, lifecycle callbacks, and structured logging.

### 3. True Recursion (Missing Locally)

Upstream implements the paper's core idea -- recursive subcalls:
- `rlm_query(prompt)` spawns a child RLM with its own REPL
- `rlm_query_batched(prompts)` spawns multiple children concurrently
- `depth` and `max_depth` control recursion limits
- Cost tracking aggregates across the full recursion tree

This repo has no actual recursive capability.

### 4. Multi-Backend Client System (Missing Locally)

Upstream has a `rlm/clients/` package with a factory pattern:
- `BaseLM` abstract class with `completion()` / `acompletion()` / `get_usage_summary()`
- Concrete implementations for: OpenAI, Anthropic, Gemini, LiteLLM, Portkey, Azure OpenAI
- OpenRouter and Vercel via the OpenAI client with custom base URLs
- Per-client timeouts

This repo uses raw OpenAI API calls in `rlm/utils/llm.py`.

### 5. Execution Environments (Missing Locally)

Upstream has a `rlm/environments/` package:
- `BaseEnv` with `SupportsPersistence` and `SupportsCustomTools` mixins
- **Non-isolated**: `LocalREPL` (Python exec), `DockerREPL` (Docker container)
- **Isolated (cloud sandboxes)**: `ModalREPL`, `PrimeREPL`, `DaytonaREPL`, `E2BREPL`
- TCP socket protocol (4-byte length prefix + JSON) for non-isolated env IPC
- HTTP broker pattern (Flask) for isolated cloud sandboxes

This repo has a single REPL in `rlm/repl.py`.

### 6. IPC / LM Handler (Missing Locally)

Upstream has `rlm/core/lm_handler.py` -- a multi-threaded TCP socket server:
- Routes LLM requests between REPL code and the parent RLM process
- Supports both single and batched requests
- Each request specifies `model` and `depth` for proper routing
- Handles broken pipes gracefully during parallel execution

### 7. Type System (Missing Locally)

Upstream has `rlm/core/types.py` with:
- `ClientBackend` / `EnvironmentType` literal types
- `ModelUsageSummary` / `UsageSummary` dataclasses for cost tracking
- `CodeBlock`, `REPLResult`, `RLMChatCompletion`, `RLMIteration`, `RLMMetadata`, `QueryMetadata`

### 8. Custom Tools (Missing Locally)

Upstream supports injecting user-defined functions/data into the REPL:
- `ToolInfo` dataclass with `is_callable` detection
- Reserved name protection (`llm_query`, `rlm_query`, `FINAL_VAR`, etc.)
- Automatic prompt injection for tool documentation

### 9. Context Compaction (Missing Locally)

Upstream supports automatic conversation compaction when approaching token limits:
- Configurable via `compaction` flag and `compaction_threshold_pct`
- Uses LLM to summarize prior conversation history

---

## What This Repo Has That Upstream Doesn't

### 1. System Log Analysis Focus
- `demo_log_analysis.py` -- dedicated log analysis demo
- `examples/` with specialized analysis scripts: GC analysis, jstack, pmstack, pstack, strace, log analysis
- System prompts optimized for debugging and log correlation

### 2. Internal Review Documentation
- `docs/CRITICAL_REVIEW.md` -- 908-line critical review of the implementation
- `docs/CODE_REVIEW.md` -- code review notes
- `docs/ASYNC_DEPTH_FEATURES.md` -- async/depth feature analysis
- `docs/IMPLEMENTATION_SUMMARY.md` -- implementation summary
- `docs/TRUE_ASYNC_IMPLEMENTATION.md` -- async implementation notes

### 3. Custom Prompts for Debugging
- Specialized system prompts for log analysis and multi-file correlation
- Adaptive prompts for different debugging scenarios

---

## Files Only in This Repo (not in upstream)
```
.env.example
demo_log_analysis.py
docs/ASYNC_DEPTH_FEATURES.md
docs/CODE_REVIEW.md
docs/CRITICAL_REVIEW.md
docs/IMPLEMENTATION_SUMMARY.md
docs/TRUE_ASYNC_IMPLEMENTATION.md
examples/README.md
examples/gc_analysis.py
examples/jstack_analysis.py
examples/log_analysis.py
examples/pmstack_analysis.py
examples/pstack_analysis.py
examples/strace_analysis.py
main.py
requirements.txt
rlm/logger/repl_logger.py
rlm/logger/root_logger.py
rlm/repl.py
rlm/rlm.py
rlm/rlm_repl.py
rlm/utils/llm.py
rlm/utils/utils.py
test_true_async.py
tests/test_async_depth.py
tests/test_basic.py
tests/test_cost_tracking.py
tests/test_regex_fixes.py
```

## Files Only in Upstream (not in this repo)
```
.gitattributes, .github/workflows/*, .pre-commit-config.yaml, .python-version
AGENTS.md, CONTRIBUTING.md, LICENSE, MANIFEST.IN, Makefile
pyproject.toml, uv.lock
rlm/core/* (rlm.py, types.py, lm_handler.py, comms_utils.py)
rlm/clients/* (openai.py, anthropic.py, gemini.py, litellm.py, portkey.py, azure_openai.py, base_lm.py)
rlm/environments/* (base_env.py, local_repl.py, docker_repl.py, modal_repl.py, prime_repl.py, daytona_repl.py, e2b_repl.py, constants.py)
rlm/logger/rlm_logger.py, rlm/logger/verbose.py
rlm/utils/exceptions.py, rlm/utils/parsing.py, rlm/utils/token_utils.py, rlm/utils/rlm_utils.py
examples/* (quickstart.py, docker_repl_example.py, modal_repl_example.py, etc.)
tests/* (16 new test files)
docs/* (full Next.js documentation site)
visualizer/* (full Next.js trajectory visualizer app)
media/* (teaser.png, visualizer.png, paper_preview.png)
```

---

## Recommendations

1. **Adopt upstream as the base**: The upstream repo is architecturally superior with a modular design, proper packaging, and the core recursive capability actually implemented. Consider rebasing this work on top of it.

2. **Port the log analysis use case**: The specialized debugging prompts and log analysis examples from this repo could be valuable additions to upstream as example scripts or a contrib module.

3. **Merge the review documentation**: The critical reviews and implementation notes contain useful analysis that could inform upstream development.

4. **Align on client/environment abstractions**: If continuing independent development, the multi-backend and multi-environment patterns from upstream should be adopted to avoid lock-in to a single LLM provider.
