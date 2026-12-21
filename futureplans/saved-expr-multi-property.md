# A saved expression grouped by more than one property, or per compartment or per edge

**Status:** open. Not scheduled. Left out of step 53 (`plans/phase-m-revised.plan.md`) on purpose.  
**Where:** `SavedExpr` in `src/summer4/results/plan.py` (`over: Property | None`);
`OutputSet._lift` in `src/summer4/results/outputset.py`; the save expansion in
`src/summer4/flows/compiled.py`.

## Problem

`OutputSet` saves each largest step-stage subtree of an expression as a `SavedExpr`. Its value
is a scalar (one series) or grouped by one property (`over`, one series per trait, for
example a `ForceOfInfection` by age). Three shapes raise today:

- a value grouped by two properties (a rate per age and per region);
- a value with one entry per compartment (a rate expression over the state array);
- a value with one entry per edge.

The first can be saved as two outputs or by `FlowMass(group_by=...)`; the other two have no
route except `Capture` plus `GroupedOutput` or a `FlowMass`.

## Done looks like

Decide the value type first (a `PropertyData` over a joint map, or a flat array with a
`PropertyMap`), then let `SavedExpr(over=(age, region))` and per-compartment values save
into one buffer of shape `(n_saves, n_groups)`, with a jaxpr size that does not grow with the
number of save times. Test against a hand-built `Capture` of the same quantity.
