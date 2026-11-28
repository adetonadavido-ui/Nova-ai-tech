# Computer networks and the internet

## How networks communicate
A computer network connects devices so they can exchange data. A protocol defines the format and rules of communication. The internet is a network of networks that uses the Internet Protocol suite. Devices use IP addresses for routing, while ports identify application services on a host.

The Domain Name System translates human-readable domain names into records such as IP addresses. DNS answers can be cached, so changes may take time to appear everywhere. A domain name is not proof that a website is legitimate; users should check the exact spelling and use trusted links.

## TCP, UDP, and HTTP
Transmission Control Protocol provides an ordered byte stream with connection management and retransmission. User Datagram Protocol provides datagrams with less built-in delivery coordination; applications may add their own reliability. Neither protocol is universally better. The application’s latency, reliability, and message requirements determine the choice.

HTTP defines request and response semantics for web communication. HTTPS protects HTTP traffic using TLS, which helps provide encryption, integrity, and server authentication. HTTPS does not guarantee that a website is honest or that its content is accurate.

## APIs
An API is a contract through which software components communicate. A well-designed HTTP API documents routes, methods, request schemas, response schemas, authentication, authorization, rate limits, and error behavior. Use bounded payload sizes and timeouts. Do not expose internal error traces or credentials to clients.

## Reliability
Networks fail in ordinary ways: connections time out, DNS lookups fail, servers return errors, and requests may be interrupted after a server has processed them. Use bounded retries with backoff for operations that are safe to repeat. For state-changing operations, use idempotency keys or another duplicate-prevention strategy.

## Security
Use TLS for data in transit, keep secrets out of URLs and logs, validate certificates, and restrict cross-origin access to known application origins. Treat data from remote services as untrusted input. Avoid server-side request forgery by blocking loopback, private, link-local, and metadata addresses when fetching user-supplied URLs, and re-check destinations after redirects.

## Diagnosis
Separate DNS, connection, TLS, HTTP, and application errors. Record request IDs, latency, status codes, and safe diagnostic details without recording passwords, access tokens, or private message content.
