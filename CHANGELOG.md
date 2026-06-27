# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.6] - 2026-06-27

### Fixed
- **Hermes v0.16.0+ compatibility**: Accept `api_mode` parameter in `LcmContextEngine.update_model()` (thanks @ittarwaqas, @kopertop, @vgocoder for reporting)
- **Concurrent session conflicts**: Add schema-ready fast-path to skip migrations when schema already exists, preventing "database is locked" errors when multiple sessions start simultaneously
- **Connection reuse**: `initialize_database()` now reuses existing DB instance for same path instead of close/reopen, fixing "Cannot operate on a closed database" errors
- Trailing whitespace lint errors in docstrings

## [0.1.5] - 2026-04-15

### Changed
- Removed symlink hack, use `hermes_agent.plugins` entry point instead
- Better plugin system integration

## [0.1.0] - 2026-04-15

### Added
- Initial Python port of [lossless-claw](https://github.com/Martian-Engineering/lossless-claw) v0.9.1 (Martian Engineering)
- DAG-based lossless context management for [Hermes Agent](https://github.com/NousResearch/hermes-agent)
- SQLite storage with FTS5 full-text search and WAL mode
- Leaf and condensed compaction passes with depth-aware summarization
- Cache-aware compaction with hot/cold/warm cache state tracking
- Circuit breaker pattern for LLM provider resilience
- Context assembly with fresh-tail protection
- Agent tools: `lcm_grep`, `lcm_describe`, `lcm_expand`
- Progressive message ingestion with identity-hash deduplication
- Unicode-aware token estimation (CJK, emoji support)
- Three-tier configuration (env vars > plugin.yaml > defaults)
- Dynamic leaf chunk sizing
- Standalone library mode (works without Hermes Agent installed)
- Comprehensive test suite (138 tests)
- GitHub Actions CI pipeline (Python 3.10–3.13)
- PyPI packaging via hatch
