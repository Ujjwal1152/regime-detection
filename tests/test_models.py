"""Model contract tests.

- Transition matrix rows sum to 1.
- Filtered probabilities sum to 1 per date.
- State relabeling by emission vol is stable across refits.
- Student-t dof estimates stay in (2, 100).
"""
