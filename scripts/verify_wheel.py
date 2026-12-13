"""Exercise an installed core wheel in a clean environment, outside the checkout."""

import argparse
from importlib import import_module, metadata, util
import json
from pathlib import Path
import pkgutil
import sysconfig

import numpy as np
import cml
from cml.experiments import resource_allocation, tracking
from cml.inverse import fit_decay
from cml.linalg import conjugate_gradient


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    installed = Path(cml.__file__).resolve()
    purelib = Path(sysconfig.get_path("purelib")).resolve()
    if not installed.is_relative_to(purelib):
        raise ValueError("the import must resolve inside the installed wheel environment")
    optional = [
        name
        for name in ("pandas", "sklearn", "matplotlib", "pytest", "nbformat")
        if util.find_spec(name) is not None
    ]
    if optional:
        raise ValueError(f"expected a core-only environment, found {optional}")
    modules = sorted(m.name for m in pkgutil.iter_modules(cml.__path__, "cml."))
    for name in modules:
        import_module(name)
    version = metadata.version("computational-methods-lab")
    assert version == cml.__version__
    result = conjugate_gradient(np.diag([0.1, 2, 13]), [0.1, 2, 13], preconditioner="jacobi")
    assert result.converged and result.iterations == 1
    np.testing.assert_allclose(result.x, np.ones(3))
    time = np.linspace(0.0, 4.0, 15)
    fit = fit_decay(time, 1.3 * np.exp(-0.8 * time) + 0.2, sigma=0.04, fit_offset=True)
    np.testing.assert_allclose(fit["parameters"], [1.3, 0.8, 0.2], atol=1e-8)
    allocation, path = resource_allocation(), tracking()
    assert allocation["integer_value"] == 12 and path["filtered_rmse"] < path["raw_rmse"]
    report = {
        "version": version,
        "import_from_wheel_site_packages": True,
        "installed_distributions": sorted(d.metadata["Name"] for d in metadata.distributions()),
        "imported_modules": modules,
        "jacobi_iterations": result.iterations,
        "noiseless_fit": fit["parameters"].tolist(),
        "integer_optimum": allocation["integer_value"],
        "tracking_rmse": path["filtered_rmse"],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Verified core wheel {version}, {len(modules)} modules")


if __name__ == "__main__":
    main()
