---
name: ds-planner
description: Plan an end-to-end supervised data-science run with explicit splits, success metrics, and anti-leakage gates.
---

# DS Planner

Create a run contract before fitting anything. State the target, task type, primary and secondary metrics, baseline, split strategy, final hold-out policy, and stop conditions.

Use a stratified classification split; reserve the hold-out before fitting learned transforms; select models using training-only cross-validation; compare against a simple baseline; and treat a failed leakage check as `fix-first`.
