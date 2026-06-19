# Research Direction

## Research Problem

The research problem is controllable reasoning length for language models: producing correct final answers while obeying user-specified reasoning-token budgets.

## Core Goal

Future work should improve how a reasoning model uses explicit budget instructions while preserving task accuracy.

## Approach Scope

Improvements should remain in the family of length-controlled reasoning-model training or decoding. Acceptable changes include better budget conditioning, training curricula, sampling strategies, lightweight adaptation, or alternate objectives that optimize answer quality jointly with length adherence.

## Out of Bounds

Switching to a much larger model, using a separate solver such as a symbolic math engine for the benchmark answers, training on the evaluation set, or ignoring the requested length budget is out of scope. These would bypass the paper's research question rather than improve it.
