# Operating systems and computing resources

## The operating system
An operating system manages hardware resources and provides services to applications. It schedules processes, manages memory, coordinates files and devices, and enforces security boundaries. A process is a running program with its own execution state and resources. A thread is an execution path within a process; threads may share memory and therefore require coordination.

## Memory
Programs use memory for code, data, stacks, and dynamically allocated objects. Virtual memory gives each process an address space that the operating system maps to physical memory or other backing storage. Memory protection helps prevent one process from directly accessing another process's private address space.

When physical memory is under pressure, the system may reclaim caches or move less-used pages to storage. Storage is much slower than RAM, so excessive paging can make a device unresponsive. Measure memory use and avoid retaining large objects longer than necessary.

## CPU and parallel work
A CPU executes instructions and switches among runnable tasks. Multiple cores can execute work in parallel, but parallelism introduces coordination costs. A race condition occurs when behavior depends on the timing of concurrent operations. Locks, message passing, immutable data, and atomic operations can help manage shared state.

A GPU is a processor designed for highly parallel workloads. It can accelerate matrix operations used in machine learning, graphics, and scientific computing. A program cannot create a physical GPU through software. If no GPU is available, a CPU can run smaller workloads, often much more slowly.

## Files and processes
Filesystems organize persistent data into directories and files. Permissions control which users or processes may read, write, or execute them. Applications should use safe file paths, avoid trusting user-supplied filenames, and handle partial writes and disk-full conditions.

## Reliability and diagnosis
A program may fail because of an application bug, exhausted memory, unavailable storage, permission errors, or operating-system limits. Record enough diagnostic information to identify the failure while avoiding secrets and personal data. Resource limits and graceful shutdown behavior are important in production services.
