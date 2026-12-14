# Numerical Solution of a Coupled Boundary Value Problem

Python implementation for solving a coupled boundary value problem (BVP) using the shooting method, Newton's root-finding iteration, convergence verification, and Richardson extrapolation.

## Overview
This repository solves a system of coupled ordinary differential equations subject to two-point boundary conditions by reformulating the BVP into an iterative initial value problem (IVP). The scripts evaluate Newton iteration convergence, Richardson extrapolation accuracy, and parameter sensitivity (including large-parameter regimes), then export formatted LaTeX tables from the simulation results.

## Repository Structure
```text
├── bvp_shooting.py      # Shooting method solver, Newton iterations, and parameter studies
├── make_tables.py       # Parses simulation outputs (results.json) into LaTeX tables
├── LICENSE              # MIT License
└── README.md            # Project documentation
