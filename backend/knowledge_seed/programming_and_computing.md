# Programming and computing foundations

## How programs work
A program is a sequence of instructions executed by a computer. Source code is written in a programming language, translated or interpreted by tools, and executed by a runtime or operating system. A bug is a defect that causes behavior to differ from the intended behavior. Debugging means reproducing the issue, narrowing down its cause, changing the code, and checking the result.

## Core concepts
- A variable is a named reference to a value.
- A data type describes the kind of value and the operations that make sense for it.
- A conditional selects a path based on a true-or-false expression.
- A loop repeats a block while a condition or sequence requires it.
- A function packages reusable behavior behind inputs and outputs.
- A data structure organizes values for efficient access and modification.
- An algorithm is a finite, well-defined procedure for solving a problem.

## Problem decomposition
Break a large problem into smaller tasks with clear inputs, outputs, and responsibilities. Write a simple example before writing complex code. Identify edge cases, invalid input, and expected failures. Prefer readable code and clear names over clever tricks.

## Web application architecture
A browser frontend renders the user interface. A backend validates requests, enforces authorization, and applies business rules. A database persists records. An API is the contract between components. Never rely on frontend checks alone for security. Keep private credentials on the server.

## Data and databases
Relational databases organize data into tables with rows and columns. Primary keys identify records. Foreign keys express relationships. Constraints protect data integrity. Indexes can speed up reads but add storage and write overhead. Transactions group operations so they succeed or fail consistently. Use parameterized queries and least-privilege database roles.

## Version control and collaboration
Git records project history as commits. A branch isolates a line of work. A pull request or code review lets others inspect changes before integration. Commit messages should describe the change. Do not commit passwords, API keys, personal data, build artifacts, or private model checkpoints.

## Performance and reliability
Measure before optimizing. Consider algorithmic complexity, memory use, network latency, database query count, and payload size. Handle timeouts and errors. Use caching only when invalidation and freshness are understood. Keep backups and test recovery.

## Learning path
Start with variables, types, conditions, loops, functions, collections, and debugging. Then build small command-line programs. Learn HTML, CSS, and JavaScript for browser interfaces; learn a backend language and SQL for server work. Build projects in small increments and document what each component does.
