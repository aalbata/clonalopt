# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Ali Al Bataineh
"""RC51 to RC57: livestock feed ration optimization (beef cattle cases 1 to 4, dairy cattle
cases 1 to 3).

In every problem x_j is the daily amount of feed ingredient j in kg (bounds 0 to 10) and the
objective is the cost of the ration, sum_j C_j x_j. The ingredient properties come from two
tables of the official code; column j of a table describes ingredient j, and the rows are
numbered from 1 below.

Beef cattle table FunctionRM_feed.txt, 7 rows by 59 ingredients:
    row 1  cost C_j per kg of ingredient (objective)
    row 2  dry-matter fraction; h1 fixes the dry-matter intake sum_j x_j DM_j
    row 3  moisture fraction (1 minus row 2 in every column except column 12, 0.1066 against
           0.1060); g11 and g12 bound the moisture fraction of the ration,
           sum_j x_j MC_j / sum_j x_j
    row 4  total digestible nutrients (TDN) fraction; g3 and g4 bound sum_j x_j TDN_j
    row 5  crude protein (CP) fraction; g1 and g2 bound sum_j x_j CP_j (column 53 holds 2.81,
           the only entry of this row above 1)
    row 6  calcium fraction; g5 and g6 bound sum_j x_j Ca_j
    row 7  phosphorus fraction; g7 and g8 bound sum_j x_j P_j
Ingredients 1 to 17 are roughages: g9 and g10 bound their share of the ration mass,
sum_{j <= 17} x_j / sum_j x_j. Ingredients 34 to 59 are concentrates: g13 and g14 bound their
total mass in kg. Ingredients 18 to 33 belong to neither group. Both groups are fixed index
ranges; the table holds no roughage or concentrate row. The two mass shares (g9 to g12) are
not defined for the empty ration x = 0, where they are NaN, as in the official code.

Dairy cattle table FunctionRM_dairy.txt, 14 rows by 64 ingredients:
    row 1       cost C_j per kg of ingredient (objective)
    row 2       methionine coefficient (h2)
    row 3       lysine coefficient (h3)
    rows 2-11   ten amino-acid coefficients; their column sum is the metabolizable-protein
                coefficient of h6 (rows 4 to 11 enter only through this sum)
    row 12      metabolizable energy coefficient (h1)
    row 13      calcium fraction (h4)
    row 14      phosphorus fraction (h5)
The dairy problems have no inequality constraints, so g is empty.

The definitions name the nutrients but not the table rows. The beef rows follow from the
constraint names and the data (row 3 equals 1 minus row 2). The dairy rows follow from the
published nutrient list, the mineral columns 47 to 50 (rows 13 and 14 hold 0.22 to 0.38 and
0.0002 to 0.193, every other nutrient row is zero) and the requirements in the code
(methionine 0.34 to 0.42 times lysine, protein 1.0 to 2.6 kg, energy 25.7 to 65.2 in the
units of row 12).
"""

from typing import List, NamedTuple, Tuple

import numpy as np

from ..core import load_data, no_constraints, register

BEEF_TABLE = "FunctionRM_feed.txt"
"""Ingredient table of the beef cattle problems (7 rows by 59 ingredients)."""

DAIRY_TABLE = "FunctionRM_dairy.txt"
"""Ingredient table of the dairy cattle problems (14 rows by 64 ingredients)."""

# Rows of the beef table (0-based indices).
BEEF_COST = 0
BEEF_DRY_MATTER = 1
BEEF_MOISTURE = 2
BEEF_TDN = 3
BEEF_PROTEIN = 4
BEEF_CALCIUM = 5
BEEF_PHOSPHORUS = 6

ROUGHAGE = slice(0, 17)
"""Columns of the roughage ingredients 1 to 17 of the beef table."""

CONCENTRATE = slice(33, 59)
"""Columns of the concentrate ingredients 34 to 59 of the beef table."""

# Rows of the dairy table (0-based indices).
DAIRY_COST = 0
DAIRY_METHIONINE = 1
DAIRY_LYSINE = 2
DAIRY_AMINO_ACIDS = slice(1, 11)
DAIRY_ENERGY = 11
DAIRY_CALCIUM = 12
DAIRY_PHOSPHORUS = 13

Limits = Tuple[float, float]


class BeefRequirements(NamedTuple):
    """Requirements of one beef cattle case; each pair is (lower limit, upper limit)."""

    dry_matter: float       # dry-matter intake, kg (equality)
    protein: Limits         # crude protein, kg
    tdn: Limits             # total digestible nutrients, kg
    calcium: Limits         # kg
    phosphorus: Limits      # kg
    roughage_share: Limits  # roughage mass divided by ration mass
    moisture: Limits        # moisture fraction of the ration
    concentrate: Limits     # concentrate mass, kg


class DairyRequirements(NamedTuple):
    """Equality targets of one dairy cattle case, in the column order of h."""

    energy: float      # metabolizable energy (h1)
    methionine: float  # kg (h2)
    lysine: float      # kg (h3)
    calcium: float     # kg (h4)
    phosphorus: float  # kg (h5)
    protein: float     # metabolizable protein, kg (h6)


BEEF_CASES = {
    51: BeefRequirements(6.9, (1.090, 2.170), (4.870, 5.200), (0.043, 0.086), (0.023, 0.046),
                         (0.295, 0.36), (0.3, 0.4712), (9.2, 11.5)),
    52: BeefRequirements(9.8, (1.280, 2.560), (7.300, 7.810), (0.005, 0.094), (0.031, 0.062),
                         (0.2, 0.24), (0.3, 0.4), (9.8, 16.4)),
    53: BeefRequirements(8.7, (1.170, 2.340), (6.940, 7.430), (0.038, 0.076), (0.034, 0.068),
                         (0.085, 0.111), (0.25, 0.4), (11.6, 14.5)),
    54: BeefRequirements(5.6, (0.56, 1.12), (3.23, 3.46), (0.018, 0.036), (0.0116, 0.040),
                         (0.25, 0.9), (0.3, 0.4384), (7.470, 9.340)),
}
"""Requirements of the four beef cattle cases, keyed by problem number."""

DAIRY_CASES = {
    55: DairyRequirements(25.67, 0.0218, 0.062, 0.034, 0.021, 0.999),
    56: DairyRequirements(65.24, 0.066, 0.159, 0.103, 0.052, 2.644),
    57: DairyRequirements(30.05, 0.0259, 0.077, 0.096, 0.025, 1.214),
}
"""Requirements of the three dairy cattle cases, keyed by problem number."""


def _row_sum(values):
    """Sum of each row, added from the first column to the last.

    The fixed order makes every result independent of the number of rows and of the memory
    layout of the input.
    """
    return np.cumsum(values, axis=1)[:, -1]


def _total(x, coefficients):
    """Total sum_j x_j a_j of one ingredient property for each design (row of x)."""
    return _row_sum(x * coefficients)


def _within(value, limits: Limits) -> List[np.ndarray]:
    """The pair of constraints low - value <= 0 and value - high <= 0."""
    low, high = limits
    return [low - value, value - high]


def _beef(x, req: BeefRequirements):
    """Cost, the 14 inequality constraints and the dry-matter equality of a beef ration."""
    table = load_data(BEEF_TABLE)
    mass = _row_sum(x)
    protein = _total(x, table[BEEF_PROTEIN])
    tdn = _total(x, table[BEEF_TDN])
    calcium = _total(x, table[BEEF_CALCIUM])
    phosphorus = _total(x, table[BEEF_PHOSPHORUS])
    # Shares of the ration mass; the empty ration x = 0 gives 0/0 = NaN.
    roughage_share = _row_sum(x[:, ROUGHAGE]) / mass
    moisture = _total(x, table[BEEF_MOISTURE]) / mass
    concentrate = _row_sum(x[:, CONCENTRATE])
    g = np.column_stack(
        _within(protein, req.protein)
        + _within(tdn, req.tdn)
        + _within(calcium, req.calcium)
        + _within(phosphorus, req.phosphorus)
        + _within(roughage_share, req.roughage_share)
        + _within(moisture, req.moisture)
        + _within(concentrate, req.concentrate)
    )
    h = (_total(x, table[BEEF_DRY_MATTER]) - req.dry_matter)[:, None]
    return _total(x, table[BEEF_COST]), g, h


def _dairy(x, req: DairyRequirements):
    """Cost and the six nutrient equalities of a dairy ration."""
    table = load_data(DAIRY_TABLE)
    # Column sums of rows 2 to 11, added from row 2 to row 11.
    protein_coefficients = np.cumsum(table[DAIRY_AMINO_ACIDS], axis=0)[-1]
    h = np.column_stack([
        _total(x, table[DAIRY_ENERGY]) - req.energy,
        _total(x, table[DAIRY_METHIONINE]) - req.methionine,
        _total(x, table[DAIRY_LYSINE]) - req.lysine,
        _total(x, table[DAIRY_CALCIUM]) - req.calcium,
        _total(x, table[DAIRY_PHOSPHORUS]) - req.phosphorus,
        _total(x, protein_coefficients) - req.protein,
    ])
    return _total(x, table[DAIRY_COST]), no_constraints(x.shape[0]), h


@register(51)
def _rc51(x):
    """Beef cattle ration (case 1): amounts x1..x59 of 59 ingredients in kg; minimize the
    cost subject to nutrient limits and a dry-matter intake of 6.9 kg."""
    return _beef(x, BEEF_CASES[51])


@register(52)
def _rc52(x):
    """Beef cattle ration (case 2): amounts x1..x59 of 59 ingredients in kg; minimize the
    cost subject to nutrient limits and a dry-matter intake of 9.8 kg."""
    return _beef(x, BEEF_CASES[52])


@register(53)
def _rc53(x):
    """Beef cattle ration (case 3): amounts x1..x59 of 59 ingredients in kg; minimize the
    cost subject to nutrient limits and a dry-matter intake of 8.7 kg."""
    return _beef(x, BEEF_CASES[53])


@register(54)
def _rc54(x):
    """Beef cattle ration (case 4): amounts x1..x59 of 59 ingredients in kg; minimize the
    cost subject to nutrient limits and a dry-matter intake of 5.6 kg."""
    return _beef(x, BEEF_CASES[54])


@register(55)
def _rc55(x):
    """Dairy cattle ration (case 1): amounts x1..x64 of 64 ingredients in kg; minimize the
    cost subject to six nutrient equalities."""
    return _dairy(x, DAIRY_CASES[55])


@register(56)
def _rc56(x):
    """Dairy cattle ration (case 2): amounts x1..x64 of 64 ingredients in kg; minimize the
    cost subject to six nutrient equalities."""
    return _dairy(x, DAIRY_CASES[56])


@register(57)
def _rc57(x):
    """Dairy cattle ration (case 3): amounts x1..x64 of 64 ingredients in kg; minimize the
    cost subject to six nutrient equalities."""
    return _dairy(x, DAIRY_CASES[57])
