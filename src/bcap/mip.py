"""Exact time-indexed MIP for the discrete BAP + QCAP, solved with HiGHS (scipy.optimize.milp).

Binary x[i,b,q,t] = 1 if vessel i starts at berth b in hour t with q cranes.
  min  sum cost[i,b,q,t] * x
  s.t. each vessel starts exactly once;
       each berth serves at most one vessel in each hour;
       cranes in use in each hour <= cranes available in that hour.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix

from .core import INF, CostModel, Instance


def solve_mip(inst: Instance, cm: CostModel | None = None, time_limit: float = 60.0) -> dict:
    """Solve to optimality or to the time limit; returns schedule, cost and dual bound."""
    cm = cm or CostModel(inst)
    T, B, n = inst.horizon, len(inst.berth_lengths), len(inst.vessels)
    var, cost, rows, cols, vals = [], [], [], [], []
    for i, v in enumerate(inst.vessels):
        for b in inst.compatible(v):
            for q in range(v.qmin, v.qmax + 1):
                c = cm.start_costs(v, b, q)
                p = inst.duration(v, q)
                for t in np.flatnonzero(c < INF):
                    j = len(var)
                    var.append((v.id, b, int(t), q))
                    cost.append(c[t])
                    rows.append(i)
                    cols.append(j)
                    vals.append(1)
                    for h in range(t, t + p):
                        rows.append(n + b * T + h)
                        cols.append(j)
                        vals.append(1)
                        rows.append(n + B * T + h)
                        cols.append(j)
                        vals.append(q)
    m = n + B * T + T
    A = csr_matrix((vals, (rows, cols)), shape=(m, len(var)))
    lo = np.concatenate((np.ones(n), np.full(B * T + T, -np.inf)))
    hi = np.concatenate((np.ones(n), np.ones(B * T), np.asarray(inst.cranes, dtype=float)))
    res = milp(c=np.asarray(cost), constraints=LinearConstraint(A, lo, hi),
               integrality=np.ones(len(var)), bounds=Bounds(0, 1),
               options={"time_limit": time_limit, "mip_rel_gap": 0.0, "presolve": True})
    out = {"status": int(res.status), "optimal": res.status == 0, "n_vars": len(var),
           "schedule": None, "cost": None, "bound": None}
    if res.x is not None:
        chosen = np.flatnonzero(res.x > 0.5)
        out["schedule"] = {var[j][0]: (var[j][1], var[j][2], var[j][3]) for j in chosen}
        out["cost"] = cm.total(out["schedule"])
        bound = getattr(res, "mip_dual_bound", None)
        out["bound"] = float(bound) if bound is not None else None
    return out
