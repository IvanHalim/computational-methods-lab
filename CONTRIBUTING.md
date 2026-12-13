# Contributing

A chapter is complete when its example runs from a clean state, its answer is
checked, and its assumptions are explicit. Adding a heading or a wrapper import
does not count as adding an implemented method.

1. Put reusable code in `src/cml/` with clear inputs, outputs, and limitations.
2. Add meaningful tests: an analytic answer, an independent reference, an
   invariant, a failure condition, or a convergence property.
3. Write the teaching walkthrough in `scripts/build_notebooks.py`; regeneration
   creates notebook sources and clears outputs. The checked-in notebooks remain
   usable without running the generator.
4. Update the coverage table and API guide. Distinguish a custom method from a
   library-based example. Record dataset provenance and attribution.
5. Run tests, lint, full notebook execution, and HTML export. Inspect relevant
   figures and refresh evidence only after successful execution.

```bash
python -m pytest
python -m ruff check src tests scripts
python scripts/build_notebooks.py
python scripts/execute_notebooks.py --in-place
python scripts/export_book.py
python scripts/reproduce_results.py
```

For socket-restricted hosts, use `--engine process` and record that limitation.
Do not weaken numerical checks merely to pass a failure: inspect the method,
assumptions, sample variability, and computational budget first. Randomized tests
use fixed seeds and broad scientific tolerances, not exact sampled decimals.

MathJax assets are vendored for offline reading. Updating them requires preserving
their license and rechecking formula rendering. No task in this project requires
publishing to GitHub, paid APIs, GPU access, or user credentials.

Run `python scripts/build_notebooks.py --check` to compare delivered lesson inputs and the catalog with the generator without clearing outputs. A change to a replicated study belongs in `cml.studies`, `cml.inverse` or `cml.experiments` so the CLI, profile runner and notebooks use the same computation. Regenerate both the case and study JSON after changing a design. Record its seed, independent unit and work budget in the experiment guide.

The release builder takes selected project files and the MathJax TeX/SVG renderer used by the book. Keep the asset licenses and test the extracted edition with external requests blocked when changing renderer configuration. The validation report gives the wheel-only and extracted-archive checks used for this revision.
