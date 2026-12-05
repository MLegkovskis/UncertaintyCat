"""Resource admission for the OpenTURNS designs exposed by the app."""

from __future__ import annotations

from math import comb

MAXIMUM_DESIGN_DIMENSION = 64
MAXIMUM_SOBOL_INTERACTION_DIMENSION = 10
MINIMUM_SOBOL_BASE_SIZE = 64
DEFAULT_SOBOL_BASE_SIZE = 1_024
MAXIMUM_SOBOL_EVALUATIONS = 50_000
MAXIMUM_SOBOL_INPUT_CELLS = 2_000_000
MAXIMUM_PCE_TERMS = 512
MAXIMUM_PCE_DESIGN_CELLS = 1_048_576
MINIMUM_PCE_TRAINING = 30
MAXIMUM_PCE_TRAINING = 10_000
MINIMUM_PCE_VALIDATION = 20
DEFAULT_PCE_VALIDATION = 256
MAXIMUM_PCE_VALIDATION = 2_000
MAXIMUM_MORRIS_DIMENSION = 128
MAXIMUM_MORRIS_TRAJECTORIES = 100
MAXIMUM_MORRIS_INPUT_CELLS = 500_000
DEFAULT_MORRIS_TRAJECTORIES = 10


def sobol_design_multiplier(dimension: int, second_order: bool) -> int:
    """Count the A, B and mixed blocks used by SobolIndicesExperiment."""
    return 2 + dimension + (dimension if second_order and dimension != 2 else 0)


def maximum_sobol_base_size(dimension: int, second_order: bool) -> int:
    multiplier = sobol_design_multiplier(dimension, second_order)
    return min(MAXIMUM_SOBOL_EVALUATIONS, MAXIMUM_SOBOL_INPUT_CELLS // dimension) // multiplier


def pce_term_count(dimension: int, degree: int) -> int:
    """Count all terms up to the total degree in OpenTURNS' linear enumeration."""
    return comb(dimension + degree, degree)


def starter_pce_degree(dimension: int) -> int:
    return next(
        degree for degree in (3, 2, 1) if pce_term_count(dimension, degree) <= MAXIMUM_PCE_TERMS
    )


def starter_pce_training(terms: int) -> int:
    return max(256, 2 * terms)


def maximum_morris_trajectories(dimension: int, levels: int) -> int:
    # With a unit grid jump, the zero starting point can only move up.
    # For higher dimensions the upstream constructor's bound is stricter.
    distinct_limit = 2 * levels - 3 if dimension == 1 else 2 * (levels - 1) ** dimension
    return min(
        MAXIMUM_MORRIS_TRAJECTORIES,
        distinct_limit,
        MAXIMUM_MORRIS_INPUT_CELLS // (dimension * (dimension + 1)),
    )
