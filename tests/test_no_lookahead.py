"""Leakage tests -- the most important tests in the project.

Each test truncates the raw panel at a date t, rebuilds features, and
asserts feature values at t are identical to the full-sample values.
"""
