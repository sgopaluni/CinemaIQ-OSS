# Security Policy

## Supported versions

CinemaIQ is a reference architecture under active development. Only the `main` branch receives security fixes.

## Reporting a vulnerability

Please **do not** open a public GitHub issue for security vulnerabilities.

Email reports to: **security@cinemaiq.example** (replace with maintainer contact before publishing).

Include:
- A description of the issue and its impact.
- Steps to reproduce.
- The commit or release that is affected.
- Optional: a suggested fix.

We aim to acknowledge reports within 3 business days and to ship a fix or mitigation within 30 days for high-severity issues.

## Scope

In-scope:
- The reference services in `services/`.
- The Helm charts and Terraform stack in `infra/`.
- The evaluation harness in `evals/`.

Out-of-scope:
- Third-party dependencies — please report those upstream.
- The example sample data in `data/samples/` (public movie metadata).
- Misconfiguration of forks deployed to user-owned AWS accounts.

## Hardening notes

This is a *reference* architecture and is **not** production-hardened out of the box. Before deploying to a real environment:

- Replace all default credentials in `.env.example` with values from a secret manager.
- Enable authentication on the `api-gateway` (the default stub is unauthenticated).
- Restrict the AWS Load Balancer Controller ingress to known CIDRs.
- Review IRSA role policies in `infra/terraform/dev/` — they are scoped for demo, not least-privilege.
- Pin all container image digests, not tags.
- Enable Bedrock guardrails or equivalent prompt-injection mitigations on user-facing endpoints.
