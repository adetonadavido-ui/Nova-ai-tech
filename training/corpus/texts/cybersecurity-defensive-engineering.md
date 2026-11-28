# Defensive cybersecurity engineering

## Security objectives
Cybersecurity protects the confidentiality, integrity, and availability of systems and information. Confidentiality limits information to authorised people and services. Integrity protects information from unauthorised or accidental change. Availability keeps systems usable when needed. Security controls should be selected according to realistic threats and the value of the assets.

## Threat modelling
A threat model identifies assets, trust boundaries, entry points, possible adversaries, and likely failure modes. Ask what could go wrong, what would be affected, and which controls reduce the risk. Threat models should be updated when architecture or usage changes. A threat is a potential cause of harm; a vulnerability is a weakness; risk combines likelihood and impact.

## Identity and access
Authentication verifies identity. Authorization checks permission. Apply least privilege, multi-factor authentication where appropriate, secure session handling, and server-side authorization for every sensitive action. Do not assume that hiding a button in the frontend protects the underlying API.

## Application security
Validate inputs on the server, use parameterized database queries, encode output for its context, and restrict file types and sizes. Protect against cross-site scripting, injection, cross-site request forgery, insecure direct object references, and server-side request forgery. Use safe defaults and explicit allowlists. Keep dependencies updated and remove unused services.

## Secrets and data
Store API keys, database passwords, signing keys, and tokens in a managed secret store or protected environment variables. Never commit them to source control or place them in browser code. Avoid logging credentials or sensitive personal data. If a secret is exposed, revoke or rotate it and investigate the exposure.

## Incident response
Prepare to identify, contain, eradicate, recover, and learn from incidents. Preserve necessary evidence securely. Restore from known-good backups and verify service integrity. Communicate accurately with affected stakeholders and follow applicable obligations.

## Security testing
Use code review, dependency checks, configuration review, and authorised tests in environments you own or have permission to assess. A scanner finding is a lead for investigation, not a complete security verdict. Never test systems without permission.
