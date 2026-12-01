# NovaCloud Enterprise Platform — Product FAQ

Welcome to the NovaCloud Enterprise Support Knowledge Base. This document answers common questions from enterprise IT administrators, security reviewers, and developer teams regarding deployment, identity management, API usage, reliability, and billing.

## 1. Account Setup and Workspace Architecture

### How are Enterprise workspaces structured?
Each NovaCloud Enterprise agreement provisions a top-level **Organization** (`org_id`) that can contain multiple isolated **Workspaces** (for example, `production`, `staging`, and `sandbox`). Each workspace maintains separate API keys, data retention policies, audit logs, and role-based access control (RBAC) assignments. Organization Owners can enforce global security policies across all child workspaces from the Admin Console under **Organization > Security Policies**.

### What roles are supported in RBAC?
NovaCloud supports four built-in roles plus custom permission sets on the Enterprise plan:
- **Organization Owner**: Full administrative authority across billing, SSO configuration, workspace creation, and audit log exports.
- **Workspace Admin**: Manages members, service accounts, webhooks, and integration tokens within assigned workspaces.
- **Support Analyst**: Read-only access to operational dashboards, ticket telemetry, and diagnostic traces; cannot view raw secret values or modify billing.
- **Developer**: Can create and rotate scoped API keys, configure sandbox webhooks, and run query diagnostics in non-production workspaces unless granted elevated deployment rights.

### Can we enforce data residency in a specific region?
Yes. During organization provisioning, you may select **US-East (Virginia)**, **EU-Central (Frankfurt)**, or **AP-Northeast (Tokyo)** as your primary control-plane and storage region. All customer payloads, vector indices, and backups remain pinned to the chosen region. Cross-region failover is disabled by default for strict residency workspaces and must be explicitly authorized by an Organization Owner.

## 2. Single Sign-On (SSO), SCIM, and Authentication

### Which Identity Providers (IdPs) are supported?
NovaCloud supports SAML 2.0 and OpenID Connect (OIDC) out of the box with Okta, Microsoft Entra ID (formerly Azure AD), Ping Identity, OneLogin, and Google Workspace. SCIM 2.0 automated user provisioning and group-to-role mapping are included in all Enterprise tiers.

### How do we handle emergency access if our IdP has an outage?
Organization Owners can designate up to two **Break-Glass Local Accounts** protected by hardware FIDO2/WebAuthn security keys. Break-glass logins trigger an immediate high-priority webhook event (`security.break_glass.login`) and send an email alert to every Organization Owner and designated security contact. Standard members cannot bypass SSO once **Enforce SAML SSO** is enabled.

### What is the rotation policy for API keys and service tokens?
User-scoped Personal Access Tokens (PATs) expire automatically after 90 days unless configured with a shorter organizational maximum (30, 60, or 90 days). Service Account tokens support zero-downtime dual-key rotation: you can generate a secondary active key, deploy it to your secrets manager, monitor `last_used_at` telemetry to confirm traffic has migrated, and then revoke the primary key.

## 3. API Limits, Quotas, and Webhooks

### What are the default API rate limits?
Rate limits are enforced per workspace using a sliding-window token bucket algorithm:
- **Standard Ingestion API** (`/v2/documents/ingest`): 600 requests per minute, up to 25 MB per multipart batch.
- **Query & Retrieval API** (`/v2/support/query`): 1,800 requests per minute with burst capacity up to 3,000 requests per minute for 30 seconds.
- **Admin & Audit Export API** (`/v2/admin/audit-logs`): 120 requests per minute.

When a limit is exceeded, NovaCloud returns HTTP `429 Too Many Requests` with `Retry-After`, `X-RateLimit-Limit`, and `X-RateLimit-Remaining` headers. Client SDKs automatically apply exponential backoff with full jitter.

### How do webhook deliveries and retries work?
Webhooks are signed using HMAC-SHA256 in the `X-NovaCloud-Signature` header alongside a replay-protection timestamp (`X-NovaCloud-Timestamp`). Your endpoint must respond with a `2xx` status code within 5 seconds. Failed deliveries are retried with exponential backoff across 8 attempts over 24 hours (1m, 2m, 5m, 15m, 30m, 1h, 4h, 12h). After 8 consecutive failures, the webhook subscription is paused and an alert is dispatched to Workspace Admins.

## 4. Security, Compliance, and Data Retention

### What compliance certifications does NovaCloud hold?
NovaCloud maintains annual **SOC 2 Type II** attestation, **ISO/IEC 27001:2022** certification, and supports **GDPR** Data Processing Addendums (DPAs) as well as **HIPAA** Business Associate Agreements (BAAs) for eligible Healthcare Enterprise add-ons. Audit reports are available under NDA inside the Trust Portal.

### How is customer data encrypted at rest and in transit?
All external and internal service-to-service traffic is encrypted using TLS 1.3 (with TLS 1.2 minimum fallback for legacy webhook receivers). Stored data, search indices, and snapshots are encrypted at rest with AES-256-GCM. Enterprise Plus organizations can also configure Customer-Managed Encryption Keys (CMEK) via AWS KMS or Google Cloud KMS, enabling immediate cryptographic revocation if required.

### How long are audit logs and deleted documents retained?
Immutable security audit logs are retained for 365 days in hot queryable storage and can be streamed continuously to Amazon S3, Google Cloud Storage, Datadog, or Splunk SIEM. Deleted knowledge-base documents are purged from primary search indices within 60 seconds and permanently scrubbed from encrypted backups within 30 calendar days.

## 5. Support SLAs, Incident Response, and Billing

### What are the Enterprise Support response SLAs?
Support tickets are prioritized by business impact:
- **Severity 1 (Critical — Production Outage)**: 15-minute initial response, 24/7 engineering coverage, hourly status updates.
- **Severity 2 (High — Degraded Performance / Partial Impact)**: 1-hour initial response, 24/7 coverage.
- **Severity 3 (Normal — Functional Issue with Workaround)**: 4 business hours initial response.
- **Severity 4 (Low — How-To / Feature Request)**: 1 business day initial response.

### How is usage billed if we exceed our committed document or query quota?
Enterprise contracts include an annual committed capacity tier plus a 15% burst buffer at no overage penalty for temporary seasonal spikes. Sustained usage beyond 115% of committed volume triggers an automated notification at 80%, 100%, and 115% thresholds, and overages are billed monthly in arrears at the contracted unit rate rather than throttling production traffic.
