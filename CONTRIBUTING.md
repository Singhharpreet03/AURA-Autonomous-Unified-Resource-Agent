# Contributing to AURA

Thanks for your interest in contributing to AURA (Autonomous Unified Resource Agent)! This document outlines how to propose changes, report issues, and get your pull requests merged.

## Ways to Contribute

- **Bug reports** — file an issue with clear reproduction steps.
- **Feature requests** — open an issue describing the use case before writing code, so we can align on approach.
- **Code contributions** — bug fixes, new detection algorithms, integrations, documentation improvements, tests.
- **Documentation** — README clarifications, API docs, architecture notes.

## Getting Started

1. Fork the repository and clone your fork:
   ```bash
   git clone https://github.com/<your-username>/AURA-Autonomous-Unified-Resource-Agent.git
   cd AURA-Autonomous-Unified-Resource-Agent
   ```
2. Create a virtual environment and install dependencies:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   pip install -e .
   ```
3. Copy `env.example` to `.env` and fill in your local configuration.
4. Create a feature branch off `main`:
   ```bash
   git checkout -b feature/your-feature-name
   ```

## Development Guidelines

- Keep pull requests focused — one logical change per PR.
- Match the existing code style in the `agent/` package (PEP 8, type hints where practical).
- Never commit secrets, keys, `.env` files, or generated artifacts (`models/`, `backups/`, `*.pkl`) — check `.gitignore` before adding new file types.
- Add or update docstrings/comments only where behavior is non-obvious.
- If you change an API endpoint or WebSocket contract, update the relevant section of `README.md`.

## Commit Messages

Use clear, imperative commit messages, e.g. `Fix baseline rebuild race condition` rather than `fixed bug`. Reference related issues with `Fixes #123` where applicable.

## Submitting a Pull Request

1. Push your branch to your fork and open a PR against `main`.
2. Fill out the PR template, including a summary of the change and how you tested it.
3. Ensure your branch is up to date with `main` and resolves cleanly.
4. A maintainer will review your PR. Please respond to review feedback promptly — PRs with no activity for 30 days may be closed.

## Reporting Security Issues

Do **not** open a public issue for security vulnerabilities. Instead, contact the maintainers directly via GitHub (see [MAINTAINERS](README.md#maintainers)) so the issue can be triaged privately before disclosure.

## Code of Conduct

This project follows the [Code of Conduct](CODE_OF_CONDUCT.md). By participating, you agree to uphold it.

## Questions?

Open a [GitHub Discussion](https://github.com/Singhharpreet03/AURA-Autonomous-Unified-Resource-Agent/discussions) or an issue if you're unsure where to start — we're happy to point you in the right direction.
