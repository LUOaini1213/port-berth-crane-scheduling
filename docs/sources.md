# Sources

## Data

All instances in `data/instances/` are produced by `src/bcap/generator.py` from fixed seeds.
They are synthetic. They are not real port data and are not calibrated to any terminal.
`data/instances/SHA256SUMS.json` holds the SHA-256 of every committed instance file, and
`tests/test_model.py` regenerates each instance and compares it with the committed file.

No public benchmark set is included. Public BAP/QCAP instance sets exist in the literature
(for example the instances that accompany the berth-and-crane papers listed below), but for
this project I could not confirm a licence that allows redistribution, so none were downloaded,
copied or hashed. If a set with a clear licence is added later, it should be cited here with
its SHA-256 next to the generated instances.

## Methods and literature consulted

These were used as background for the model formulation and the algorithm design. The
references were written from memory and were **not re-checked online** for this repository;
treat the bibliographic details as unverified.

- Bierwirth, C. and Meisel, F. (2010). A survey of berth allocation and quay crane scheduling
  problems in container terminals. European Journal of Operational Research 202(3).
  Background for the discrete BAP and the time-invariant QCAP terminology.
- Bierwirth, C. and Meisel, F. (2015). A follow-up survey of berth allocation and quay crane
  scheduling problems in container terminals. European Journal of Operational Research 244(3).
- Meisel, F. and Bierwirth, C. (2009). Heuristics for the integration of crane productivity in
  the berth allocation problem. Transportation Research Part E 45(1). Source of the idea that
  handling time falls less than proportionally with more cranes (crane interference). The
  exponent 0.9 used here is my own assumption, not a value taken from that paper.
- Ropke, S. and Pisinger, D. (2006). An adaptive large neighborhood search heuristic for the
  pickup and delivery problem with time windows. Transportation Science 40(4). Source of the
  ALNS scheme (destroy/repair operators, adaptive weights, simulated-annealing acceptance).
- Huangfu, Q. and Hall, J. A. J. (2018). Parallelizing the dual revised simplex method.
  Mathematical Programming Computation 10. HiGHS, used here through `scipy.optimize.milp`.

## Software

- HiGHS via SciPy (`scipy.optimize.milp`), NumPy, pytest, PyYAML; versions pinned in
  `requirements.txt`.

## Not verified

- Bibliographic details above (volumes, issues, years) were not checked against the publishers.
- The vessel classes, lengths, workloads, crane ranges, priority weights, cost weights,
  interference exponent, arrival process and due-time slack are assumptions chosen to give
  instances of a plausible shape. None is a measured value from a real terminal.
- Disruption sizes (delay 4 to 12 h with 4 h notice; one crane lost for 12 to 24 h) are
  assumptions, not statistics from any port.
- No comparison with published benchmark results was made, so the absolute solution quality of
  the ALNS relative to the literature is unknown; it is only compared with the MIP in this repo.
