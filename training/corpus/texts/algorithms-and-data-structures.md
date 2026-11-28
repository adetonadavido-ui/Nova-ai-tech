# Algorithms and data structures

## What an algorithm is
An algorithm is a finite sequence of precise steps that transforms input into an output or reports that no valid result exists. A good algorithm has a clear contract: what inputs it accepts, what result it promises, and which errors it can return. Before coding, work through a small example by hand and identify boundary cases such as empty input, one item, repeated values, and invalid values.

## Common structures
An array stores an ordered sequence and supports fast access by index. A linked list stores nodes connected by references; inserting or removing a node can be efficient when its position is already known, but reaching an arbitrary position requires traversal. A stack follows last-in, first-out order. A queue follows first-in, first-out order. A hash table maps keys to values and usually provides fast average lookup, although collisions and resizing affect performance. A tree represents hierarchical relationships. A graph represents entities connected by edges and may be directed, weighted, or both.

Choose a structure based on the operations the application performs most often. A structure that is efficient for lookup may be less convenient for ordered iteration or frequent insertion.

## Complexity
Time complexity describes how an algorithm's work grows as input size grows. Space complexity describes its additional memory needs. Big-O notation describes an asymptotic upper growth bound, not the exact number of seconds. Constant, logarithmic, linear, linearithmic, quadratic, and exponential growth behave very differently as inputs become large.

For example, scanning an unsorted list for a value may take O(n) comparisons. Binary search can take O(log n) comparisons, but it requires data sorted according to the searched key. Sorting the data has a cost that must be included when comparing complete workflows.

## Correctness and testing
An invariant is a condition that remains true at a defined point in an algorithm. Loop invariants help explain why a loop produces a correct result. Test normal cases, boundary cases, invalid inputs, and adversarial patterns. Compare optimized implementations with a simple trusted baseline on small inputs. Measure real performance on representative data instead of assuming that a lower Big-O expression always wins.

## Engineering trade-offs
Readable code, predictable memory use, maintainability, and correctness matter alongside speed. Optimize a measured bottleneck, document assumptions, and preserve tests that demonstrate the behavior before and after a change.
