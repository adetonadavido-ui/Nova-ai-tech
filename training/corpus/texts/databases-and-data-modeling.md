# Databases and data modeling

## Purpose of a database
A database stores information so applications can create, retrieve, update, and delete records reliably. A data model describes the entities being stored, their attributes, and their relationships. Begin with the real-world concepts and rules before choosing tables or indexes.

## Relational design
A relational database organizes data into tables. Each row represents one record and each column represents an attribute. A primary key identifies a row. A foreign key links a row to another table and can enforce referential integrity. Constraints express rules such as required values, uniqueness, and valid ranges.

Normalization separates facts into related tables to reduce duplication and update anomalies. Denormalization deliberately duplicates or precomputes information when measured read performance justifies the extra consistency work. Neither is an absolute rule; the correct design depends on access patterns and integrity requirements.

## Transactions and consistency
A transaction groups operations into one logical unit. ACID describes atomicity, consistency, isolation, and durability. Atomicity means all operations in the transaction succeed or none do. Isolation controls how concurrent transactions interact. Durability means committed changes survive the failures covered by the database's guarantees.

Applications should use parameterized queries, validate input, and handle transaction failures. Retrying a write is safe only when the operation is designed to be idempotent or protected by a unique request identifier.

## Indexes and query performance
An index helps a database find rows without scanning an entire table. Indexes consume storage and add work to inserts, updates, and deletes. Add indexes based on measured query plans and common filters, joins, and sort orders. Avoid indexing every column without evidence.

## Security and recovery
Authentication identifies a caller; authorization determines which records that caller may access. Apply least privilege in the application and database. Row-level security can enforce ownership close to the data. Backups should be encrypted and access-controlled, and restoration should be tested. A backup that has never been restored is an unverified recovery plan.

## Data lifecycle
Collect only necessary data, define retention periods, record provenance, and provide appropriate correction and deletion processes. Keep private user records separate from shared training corpora unless explicit rights and consent permit another use.
