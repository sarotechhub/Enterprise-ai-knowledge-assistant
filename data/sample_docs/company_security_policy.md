# Enterprise Information Security Policy

## Access Control and Authentication
All employees and contractors must enable phishing-resistant multi-factor authentication (MFA) on corporate identity providers, AWS SSO, source control, and VPN access. Privileged IAM roles follow least-privilege access and require quarterly access reviews by department owners.

## Data Classification and Encryption
Corporate data is classified into four tiers: Public, Internal, Confidential, and Restricted. Confidential and Restricted assets must be encrypted at rest using AES-256 (AWS KMS managed keys) and in transit using TLS 1.3 or higher. Storing customer personally identifiable information (PII) in unencrypted local files or public S3 buckets is strictly prohibited.

## Secrets and Credential Management
API keys, database passwords, and cloud credentials must never be hardcoded in source code or committed to Git repositories. Applications must retrieve secrets from AWS Secrets Manager, IAM Roles, or runtime environment variables. Suspected credential leaks must be rotated within 30 minutes of detection.

## Password and Session Policy
Interactive SSO sessions expire after 8 hours of inactivity for standard users and 1 hour for production administrator roles. Local service accounts are disallowed unless formally approved by the Security Architecture Review Board.
