"""Evaluation package for the MinHash agent submission (COMP 480/580 Assignment 2).

Runs the four configurations (C0 baseline, C1 task reuse, C2 content reuse, C3 both) over the
datasets, grades every answer with the unchanged upstream verify.py in a subprocess, and writes
rows, summaries, sweeps and SVG figures. The core modules (minhash, policy, content) never import
this package. Entry point: ``python3 -B -m experiments <subcommand>`` from ``submission/``.
See docs/ARCHITECTURE.md for the module map.
"""
