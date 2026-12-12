---
name: ds-validator
description: Audit a data-science run for leakage, split integrity, metric coverage, reproducibility, and honest hold-out use.
---

# DS Validator

Verify stratification; split-before-fit; pipeline encapsulation; training-only CV; baseline presence; multiple metrics; untouched hold-out; fixed seed; and saved provenance. Return exactly one verdict: `go`, `fix-first`, or `stop`, with evidence and remediation. A contract violation cannot be reported as a successful run.
