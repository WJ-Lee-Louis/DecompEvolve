"""Numerically certify objective labels of declarative, variable-size LP/MILP models."""

import hashlib
import json
import math

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

TOL = 1e-6
SCHEMA = """model = {sense:"min"|"max", variables:[{name,lower,upper,integer}],
objective:[number per variable], offset:number, rows:[{a:[number per variable],lower,upper}]}.
Bounds are finite numbers or null for unbounded. Use unique variable names, booleans for integer.
Linear equalities use equal lower and upper. Keep a consistent variable order within each pair.
Return declarative JSON only, never solver code. An error model represents the same problem
except for the specific diagnosed erroneous reasoning. Report the optimum of its own objective."""


def number(x):
    if type(x) not in (int, float) or not math.isfinite(x) or abs(x) > 1e9:
        raise ValueError("invalid numeric coefficient")
    return float(x)


def bounds(item):
    lo = -np.inf if item["lower"] is None else number(item["lower"])
    hi = np.inf if item["upper"] is None else number(item["upper"])
    if lo > hi:
        raise ValueError("reversed bounds")
    return lo, hi


def solve(model):
    variables = model["variables"]
    if not isinstance(variables, list) or not 1 <= len(variables) <= 256:
        raise ValueError("unsupported variable count")
    names = [v["name"] for v in variables]
    if not all(isinstance(n, str) and n.strip() for n in names) or len(
        set(names)
    ) != len(names):
        raise ValueError("invalid variable identifiers")
    if not all(type(v["integer"]) is bool for v in variables):
        raise ValueError("unspecified domain")
    sign = {"min": 1, "max": -1}[model["sense"]]
    offset = number(model["offset"])

    def vector(values):
        if not isinstance(values, list) or len(values) != len(variables):
            raise ValueError("dimension mismatch")
        return [number(x) for x in values]

    c = np.array(vector(model["objective"]))
    rows = model["rows"]
    if not isinstance(rows, list) or len(rows) > 1024:
        raise ValueError("unsupported constraint count")
    lb, ub = map(np.array, zip(*(bounds(v) for v in variables)))
    integer = np.array([v["integer"] for v in variables])
    constraints = None
    if rows:
        a = np.array([vector(row["a"]) for row in rows])
        low, high = map(np.array, zip(*(bounds(row) for row in rows)))
        constraints = LinearConstraint(a, low, high)
    res = milp(
        sign * c,
        integrality=integer,
        bounds=Bounds(lb, ub),
        constraints=constraints,
        options={"time_limit": 10, "mip_rel_gap": 0},
    )
    if res.status != 0 or res.x is None or not np.all(np.isfinite(res.x)):
        raise ValueError("optimality not certified")
    x = res.x
    if (
        np.any(x < lb - TOL)
        or np.any(x > ub + TOL)
        or np.any(np.abs(x[integer] - np.rint(x[integer])) > TOL)
    ):
        raise ValueError("invalid optimal witness")
    if rows and (np.any(a @ x < low - TOL) or np.any(a @ x > high + TOL)):
        raise ValueError("constraint residual")
    value = float(c @ x + offset)
    if abs(value - (sign * res.fun + offset)) > TOL:
        raise ValueError("objective residual")
    # Ignore labels and row order for detecting repeated formalizations.
    payload = [
        sign,
        offset,
        list(zip(lb.tolist(), ub.tolist(), integer.tolist(), c.tolist())),
        sorted((vector(r["a"]), *bounds(r)) for r in rows),
    ]
    fingerprint = hashlib.sha256(json.dumps(payload).encode()).hexdigest()
    return {"value": value, "witness": x.tolist(), "fingerprint": fingerprint}


def certify(proposal):
    normal, wrong = (solve(proposal[key]) for key in ("model", "error_model"))
    if abs(normal["value"] - round(normal["value"])) > TOL:
        raise ValueError("benchmark requires an integer objective")
    if abs(normal["value"] - wrong["value"]) <= 2 * TOL:
        raise ValueError("target mistake does not distinguish the numeric answer")
    return {"answer": round(normal["value"]), "normal": normal, "error": wrong}
