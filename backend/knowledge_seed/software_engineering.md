# Software engineering foundations

## The development cycle
A dependable software project moves through requirements, design, implementation, verification, release, and maintenance. Requirements describe what users need and the constraints the system must respect. Design separates responsibilities into understandable components. Implementation turns the design into code. Verification checks behavior. Release makes a known version available. Maintenance fixes defects and adapts to changing needs.

## Frontend, backend, and database
The frontend is the interface a person interacts with. It validates input for usability and displays results, but it must not be trusted as the security boundary. The backend enforces permissions, validates requests, applies business rules, and coordinates services. A database stores durable records and should enforce access rules independently of the frontend.

## APIs
An API defines how software components communicate. HTTP APIs commonly use GET to read, POST to create or trigger an operation, PUT or PATCH to update, and DELETE to remove. Requests should have clear schemas, bounded input sizes, useful error responses, and authentication where required. Never place private server credentials in browser code or public repositories.

## Authentication and authorization
Authentication asks who the caller is. Authorization asks what that caller may do. A valid login does not imply permission to read every record. Enforce ownership and role checks on the server and database. Store only necessary data, protect tokens, rotate exposed secrets, and avoid logging credentials.

## Reliability
Handle timeouts, network errors, invalid responses, and service unavailability explicitly. Use bounded retries only for operations that are safe to repeat. Make create operations idempotent where practical. Keep backups and test restoration. Record structured logs without personal secrets. Monitor latency, error rates, and resource use.

## Testing and review
Unit tests check small functions. Integration tests check boundaries between components. End-to-end tests check user workflows. Security review examines access control, input handling, secret management, dependencies, and data exposure. A deployment being successful does not prove the product is correct. Report clearly which checks were actually run.

## Version control
Use small, descriptive commits and keep a recoverable history. Review changes before merging. Separate development, staging, and production settings. Never commit API keys, passwords, private user data, generated model checkpoints, or local environment files.
