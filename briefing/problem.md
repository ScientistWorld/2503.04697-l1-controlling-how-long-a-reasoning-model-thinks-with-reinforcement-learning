# Problem Definition

## Research Question

Reasoning language models often improve task accuracy by producing longer chain-of-thought outputs, but their output length is usually uncontrolled. The benchmark problem is to answer hard reasoning questions while respecting a user-specified token budget in the prompt.

## Why It Matters

Controllable reasoning length lets users trade off inference cost and accuracy predictably. A good system should avoid wasting tokens on easy problems and avoid stopping too early on hard problems.

## Success Criteria

A successful solution should produce correct final answers while keeping generated responses close to the requested budget. It should work at short budgets where uncontrolled reasoning models either ignore the request or lose accuracy under truncation.
