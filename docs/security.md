# Security Controls Matrix

| Threat / Risk | Control Implemented | Location |
| --- | --- | --- |
| **Hardcoded credentials or model IDs** | All secrets use the standard AWS credential chain (IAM Role / SSO / env vars); model IDs default to `None` and require explicit env configuration. `.env` is gitignored. | `config.py`, `.env.example`, `.gitignore` |
| **Malicious or disguised file uploads** | Allowlisted extensions (`.pdf`, `.docx`, `.txt`, `.md`), configurable size cap (`MAX_UPLOAD_SIZE_MB`), filename path-traversal stripping, PDF/DOCX magic-byte verification, binary null-byte check for text files. | `security.py` (`validate_upload`, `sanitize_filename`) |
| **Direct prompt injection** | Weighted pattern scanner detects instruction overrides, role hijacking, system-prompt exfiltration, delimiter breakouts, command smuggling, and policy bypasses. Configurable `block` / `sanitize` / `warn` modes. | `security.py`, `rag/service.py` |
| **Indirect prompt injection in documents** | Retrieved document chunks are scanned for injection patterns, sanitized before prompt insertion, and escaped to prevent closing `<document>` or `<system>` XML delimiters. | `security.py`, `rag/prompts.py`, `rag/service.py` |
| **Hallucinations / unsupported answers** | Minimum cosine similarity gate (`MIN_SIMILARITY_SCORE`) refuses queries lacking relevant evidence; system prompt enforces strict grounding and inline `[n]` citations. | `rag/service.py`, `rag/prompts.py` |
| **Vector DB filter injection** | Query metadata filters are restricted to an explicit allowlist of keys (`ALLOWED_FILTER_KEYS`) and scalar values only. | `security.py` (`sanitize_metadata_filters`) |
| **Unauthorized API access** | Optional constant-time `X-API-Key` validation using `secrets.compare_digest` on all operational endpoints (leaving `/health` reachable for orchestrators). | `api/dependencies.py` |
| **Container privilege escalation** | Both API and UI Docker images run as non-root `appuser` with minimal `python:3.12-slim` runtime layers. | `Dockerfile.api`, `Dockerfile.ui` |
| **Over-privileged AWS access** | Terraform defines private, versioned, AES-256 encrypted S3 storage with TLS-only bucket policy and an IAM role scoped strictly to that bucket and explicitly listed Bedrock model ARNs. | `terraform/main.tf` |
| **Error detail leakage** | Unhandled exceptions return a generic `500 Internal server error.` with correlation `request_id`; stack traces stay in structured server logs only. | `api/main.py` |
