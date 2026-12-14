"""Several named fits on the same simulated data: specs, entries, summary.

* normalize_fit_specs: dict or list of fit specs -> ordered, validated dict.
* _fit_entry_from_objects / _fit_entry_error: standard result entry per fit.
* flatten_multi_fit_results_for_parquet / save_multi_fit_summary_parquet:
  one-row summary per event.
The fits are run by functions_roman_rubin.run_multiple_named_fits.
"""

import numpy as np
import pandas as pd
import traceback
from pathlib import Path
from fitting.likelihood import (
    _empty_likelihood_stats,
    compute_pylima_photometric_likelihood_stats,
)


def normalize_fit_specs(
    fit_specs=None,
    fit_model=None,
    fit_parallax=None,
    fit_defaults=None,
    fit_bounds=None,
    initial_guess=None,
):
    """
    Normalize a set of requested fits.

    If ``fit_specs`` is None, this reproduces the old behavior with one fit.

    Accepted forms
    --------------
    dict:
        {
          "H0": {"model": "FSPL", "parallax": False, "bounds": {...}},
          "H1": {"model": "FSPL", "parallax": True,  "bounds": {...}},
        }

    Optional per-fit key "coordinates": None/"physical" or "log_te_rho"
    (see fitting.fit_coordinates), and "flux_method": None/"fit" or
    "bounded_profile" (see fitting.flux_profile).

    Optional per-fit keys "restart_from" (another fit key) and
    "restart_fill" (dict): the fit is run again starting from the best-fit
    values of "restart_from", completed with "restart_fill" for the
    parameters that fit does not have, and for every data set the lower
    chi2 is kept (see run_multiple_named_fits). With
    {"restart_from": "H0", "restart_fill": {"piEN": 0, "piEE": 0}} the
    parallax fit H1 also starts from the H0 solution, so chi2_H1 <= chi2_H0
    whenever that solution is inside the H1 bounds.

    list/tuple:
        [
          {"key": "H0", "model": "FSPL", "parallax": False},
          {"key": "H1", "model": "FSPL", "parallax": True},
        ]
    """

    from collections import OrderedDict

    if fit_specs is None:
        return OrderedDict({
            "fit": {
                "key": "fit",
                "label": "fit",
                "model": fit_model,
                "parallax": fit_parallax,
                "defaults": fit_defaults,
                "bounds": fit_bounds,
                "initial_guess": initial_guess,
                "coordinates": None,
                "flux_method": None,
                "restart_from": None,
                "restart_fill": None,
            }
        })

    if isinstance(fit_specs, dict):
        out = OrderedDict()

        for key, spec in fit_specs.items():
            if spec is None:
                spec = {}
            if not isinstance(spec, dict):
                raise TypeError(
                    f"fit_specs[{key!r}] debe ser un diccionario."
                )

            key = str(key)
            label = str(spec.get("label", key))

            out[key] = {
                "key": key,
                "label": label,
                "model": spec.get("model", fit_model),
                "parallax": spec.get("parallax", fit_parallax),
                "defaults": spec.get("defaults", fit_defaults),
                "bounds": spec.get("bounds", fit_bounds),
                "initial_guess": spec.get("initial_guess", initial_guess),
                "coordinates": spec.get("coordinates", None),
                "flux_method": spec.get("flux_method", None),
                "restart_from": spec.get("restart_from", None),
                "restart_fill": spec.get("restart_fill", None),
            }

        if len(out) == 0:
            raise ValueError("fit_specs no puede estar vacío.")

        _validate_restart_specs(out)

        return out

    if isinstance(fit_specs, (list, tuple)):
        out = OrderedDict()

        for k, spec in enumerate(fit_specs):
            if spec is None:
                spec = {}
            if not isinstance(spec, dict):
                raise TypeError(
                    f"fit_specs[{k}] debe ser un diccionario."
                )

            key = str(spec.get("key", f"fit_{k}"))
            label = str(spec.get("label", key))

            if key in out:
                raise ValueError(f"fit_specs contiene key duplicada: {key!r}")

            out[key] = {
                "key": key,
                "label": label,
                "model": spec.get("model", fit_model),
                "parallax": spec.get("parallax", fit_parallax),
                "defaults": spec.get("defaults", fit_defaults),
                "bounds": spec.get("bounds", fit_bounds),
                "initial_guess": spec.get("initial_guess", initial_guess),
                "coordinates": spec.get("coordinates", None),
                "flux_method": spec.get("flux_method", None),
                "restart_from": spec.get("restart_from", None),
                "restart_fill": spec.get("restart_fill", None),
            }

        if len(out) == 0:
            raise ValueError("fit_specs no puede estar vacío.")

        _validate_restart_specs(out)

        return out

    raise TypeError("fit_specs debe ser None, dict, list o tuple.")


def _validate_restart_specs(specs):
    """restart_from must name another fit; restart_fill must be a dict."""
    for key, spec in specs.items():
        source = spec.get("restart_from", None)
        fill = spec.get("restart_fill", None)

        if source is None:
            if fill is not None:
                raise ValueError(f"{key}: restart_fill requires restart_from.")
            continue

        if source == key or source not in specs:
            raise ValueError(
                f"{key}: restart_from={source!r} must be another fit key "
                f"({list(specs)})."
            )

        if fill is not None and not isinstance(fill, dict):
            raise TypeError(f"{key}: restart_fill must be a dict.")


def restart_guess_from_entry(source_entry, restart_fill=None):
    """
    Explicit initial guess {name: value} from the physical best-fit values
    of a finished fit (Roman+Rubin if available, otherwise Roman-only),
    completed or overridden by ``restart_fill``. Flux values are included
    but ignored by the guess resolver, which only takes the fit parameters.
    """
    for values_key, names_key in (
        ("best_model_physical", "physical_parameter_names"),
        ("best_model_physical_roman", "physical_parameter_names_roman"),
    ):
        values = source_entry.get(values_key, None)
        names = source_entry.get(names_key, None)

        if values is not None and names is not None:
            guess = {
                str(name): float(value)
                for name, value in zip(names, np.asarray(values, dtype=float))
            }
            guess.update(
                {str(k): float(v) for k, v in (restart_fill or {}).items()}
            )
            return guess

    raise ValueError(
        f"{source_entry.get('fit_key', '?')}: no physical best-fit values "
        "to restart from."
    )


def _finite_chi2(stats):
    try:
        value = float((stats or {}).get("chi2", np.nan))
    except (TypeError, ValueError):
        return np.nan
    return value


def merge_restart_entry(entry, restart_entry):
    """
    For each data set (Roman+Rubin, Roman-only) keep the fit, original or
    restart, with the lower chi2. The other fields of the entry (optimizer
    diagnostics, initial guess) stay those of the original fit; restart_*
    fields record the restart chi2 and which data sets used it.
    """
    out = dict(entry)

    for stats_key, fit_fields, tag in (
        (
            "likelihood_stats",
            ("best_model", "best_model_physical", "physical_parameter_names"),
            "rr",
        ),
        (
            "likelihood_stats_roman",
            (
                "best_model_roman",
                "best_model_physical_roman",
                "physical_parameter_names_roman",
            ),
            "roman",
        ),
    ):
        chi2_original = _finite_chi2(entry.get(stats_key))
        chi2_restart = _finite_chi2(restart_entry.get(stats_key))

        use_restart = bool(
            np.isfinite(chi2_restart)
            and (
                not np.isfinite(chi2_original)
                or chi2_restart < chi2_original
            )
        )

        out[f"restart_chi2_original_{tag}"] = chi2_original
        out[f"restart_chi2_{tag}"] = chi2_restart
        out[f"restart_used_{tag}"] = use_restart

        if use_restart:
            out[stats_key] = restart_entry.get(stats_key)
            for field in fit_fields:
                out[field] = restart_entry.get(field, None)

    out["restart_from"] = entry.get("restart_from", None)
    out["restart_initial_guess_values"] = restart_entry.get(
        "initial_guess_values", None
    )

    return out


def _model_vector_from_fit_object(fit_rr):
    """Extract the best-fit parameter vector from a pyLIMA fit object."""

    return np.asarray(
        fit_rr.fit_results["best_model"],
        dtype=float,
    )


def _fit_entry_from_objects(
    fit_key,
    spec,
    fit_rr,
    event_fit_rr,
    pyLIMAmodel_rr,
    fit_roman=None,
    event_fit_roman=None,
    pyLIMAmodel_roman=None,
):
    """
    Build a standard multi-fit result entry from fit objects.

    ``likelihood_stats`` is the Roman+Rubin fit and
    ``likelihood_stats_roman`` the Roman-only fit of the same spec. Without
    Rubin data only the Roman-only fit exists: the Roman+Rubin fields are
    then empty and ``has_rr_fit`` is False.
    """

    if fit_rr is None and fit_roman is None:
        raise ValueError(
            f"{fit_key}: neither a Roman+Rubin nor a Roman-only fit."
        )

    reference_fit = fit_rr if fit_rr is not None else fit_roman

    if fit_rr is not None:
        best_model = _model_vector_from_fit_object(fit_rr)
        likelihood_stats = compute_pylima_photometric_likelihood_stats(
            pyLIMAmodel_rr,
            best_model,
        )
    else:
        best_model = None
        likelihood_stats = _empty_likelihood_stats()
        likelihood_stats["error"] = "no Roman+Rubin fit (no Rubin data)"

    if fit_roman is not None:
        best_model_roman = _model_vector_from_fit_object(fit_roman)
        likelihood_stats_roman = compute_pylima_photometric_likelihood_stats(
            pyLIMAmodel_roman,
            best_model_roman,
        )
    else:
        best_model_roman = None
        likelihood_stats_roman = _empty_likelihood_stats()
        likelihood_stats_roman["error"] = "no Roman-only fit"

    optimizer_diagnostics = {
        str(key): value
        for key, value in reference_fit.fit_results.items()
        if str(key).startswith("optimizer_")
    }

    fit_timings = {
        str(key): value
        for key, value in reference_fit.fit_results.items()
        if str(key).startswith("timing_")
    }

    return {
        "status": "fitted",
        "key": str(fit_key),
        "label": str(spec.get("label", fit_key)),
        "fit_model": spec.get("model", None),
        "fit_parallax": bool(spec.get("parallax", False)),
        "fit_bounds": spec.get("bounds", None),
        "fit_defaults": spec.get("defaults", None),
        "initial_guess": spec.get("initial_guess", None),
        "initial_guess_source": reference_fit.fit_results.get("initial_guess_source", None),
        "initial_guess_parameter_order": reference_fit.fit_results.get("initial_guess_parameter_order", None),
        "initial_guess_values": reference_fit.fit_results.get("initial_guess_values", None),
        "fit_coordinates": reference_fit.fit_results.get("fit_coordinates", None),
        "flux_method": reference_fit.fit_results.get("flux_method", None),
        "best_model_physical": (
            fit_rr.fit_results.get("best_model_physical", None)
            if fit_rr is not None
            else None
        ),
        "best_model_physical_roman": (
            fit_roman.fit_results.get("best_model_physical", None)
            if fit_roman is not None
            else None
        ),
        "physical_parameter_names": (
            fit_rr.fit_results.get("physical_parameter_names", None)
            if fit_rr is not None
            else None
        ),
        "physical_parameter_names_roman": (
            fit_roman.fit_results.get("physical_parameter_names", None)
            if fit_roman is not None
            else None
        ),
        "restart_from": spec.get("restart_from", None),
        "has_rr_fit": fit_rr is not None,
        "has_roman_fit": fit_roman is not None,
        "timings": fit_timings,
        "optimizer_diagnostics": optimizer_diagnostics,
        "fit_rr": fit_rr,
        "event_fit_rr": event_fit_rr,
        "pyLIMAmodel_rr": pyLIMAmodel_rr,
        "fit_roman": fit_roman,
        "event_fit_roman": event_fit_roman,
        "pyLIMAmodel_roman": pyLIMAmodel_roman,
        "best_model": best_model,
        "best_model_roman": best_model_roman,
        "likelihood_stats": likelihood_stats,
        "likelihood_stats_roman": likelihood_stats_roman,
    }


def _fit_entry_error(fit_key, spec, error):
    """Build a standard multi-fit result entry for a failed fit."""

    return {
        "status": "error",
        "key": str(fit_key),
        "label": str(spec.get("label", fit_key)),
        "fit_model": spec.get("model", None),
        "fit_parallax": bool(spec.get("parallax", False)),
        "fit_bounds": spec.get("bounds", None),
        "fit_defaults": spec.get("defaults", None),
        "initial_guess": spec.get("initial_guess", None),
        "initial_guess_source": None,
        "initial_guess_parameter_order": None,
        "initial_guess_values": None,
        "fit_rr": None,
        "event_fit_rr": None,
        "pyLIMAmodel_rr": None,
        "fit_roman": None,
        "event_fit_roman": None,
        "pyLIMAmodel_roman": None,
        "best_model": None,
        "best_model_roman": None,
        "likelihood_stats": _empty_likelihood_stats(),
        "likelihood_stats_roman": _empty_likelihood_stats(),
        "has_rr_fit": False,
        "has_roman_fit": False,
        "error": repr(error),
        "traceback": traceback.format_exc(),
    }


def flatten_multi_fit_results_for_parquet(
    i,
    primary_fit_key,
    multi_fit_results,
    true_generator_stats=None,
    lrt_results=None,
    extra_metadata=None,
    lrt_results_roman=None,
):
    """
    Flatten multi-fit output into a single-row parquet-friendly dict.

    ``lrt_results`` is the Roman+Rubin LRT (historical columns: LRT,
    p_value_LRT, lrt_*); ``lrt_results_roman`` the Roman-only LRT
    (LRT_roman, p_value_LRT_roman, lrt_roman_*).
    """

    record = {
        "Source": int(i),
        "primary_fit_key": str(primary_fit_key),
    }

    if extra_metadata:
        for key, value in extra_metadata.items():
            record[key] = value

    for fit_key, entry in multi_fit_results.items():
        prefix = str(fit_key)
        record[f"{prefix}_status"] = entry.get("status", "")
        record[f"{prefix}_label"] = entry.get("label", "")
        record[f"{prefix}_fit_model"] = entry.get("fit_model", "")
        record[f"{prefix}_fit_parallax"] = entry.get("fit_parallax", np.nan)
        record[f"{prefix}_initial_guess"] = repr(entry.get("initial_guess", None))
        record[f"{prefix}_initial_guess_source"] = entry.get("initial_guess_source", None)
        record[f"{prefix}_initial_guess_parameter_order"] = repr(
            entry.get("initial_guess_parameter_order", None)
        )
        record[f"{prefix}_initial_guess_values"] = repr(
            entry.get("initial_guess_values", None)
        )

        # Restart diagnostics (see merge_restart_entry).
        for key, value in entry.items():
            if str(key).startswith("restart_"):
                record[f"{prefix}_{key}"] = (
                    repr(value)
                    if isinstance(value, (list, tuple, dict, np.ndarray))
                    else value
                )

        record[f"{prefix}_has_rr_fit"] = bool(entry.get("has_rr_fit", False))
        record[f"{prefix}_has_roman_fit"] = bool(entry.get("has_roman_fit", False))

        # Roman+Rubin statistics keep the historical column names; the
        # Roman-only statistics of the same spec use the "<key>_roman_" prefix.
        for stats_name, stats_prefix in (
            ("likelihood_stats", f"{prefix}_"),
            ("likelihood_stats_roman", f"{prefix}_roman_"),
        ):
            stats_payload = entry.get(stats_name, {})
            for key, value in stats_payload.items():
                if key in {"traceback"}:
                    continue
                record[f"{stats_prefix}{key}"] = value

        timing_payload = entry.get(
            "timings",
            {},
        )

        for key, value in timing_payload.items():
            record[f"{prefix}_{key}"] = value


        optimizer_payload = entry.get(
            "optimizer_diagnostics",
            {},
        )

        for key, value in optimizer_payload.items():
            record[f"{prefix}_{key}"] = value

        for model_name, model_column in (
            ("best_model", f"{prefix}_best_model"),
            ("best_model_roman", f"{prefix}_roman_best_model"),
            ("best_model_physical_roman", f"{prefix}_roman_best_model_physical"),
        ):
            if entry.get(model_name) is not None:
                try:
                    vector = np.asarray(entry.get(model_name), dtype=float)
                    record[model_column] = repr(vector.tolist())
                except Exception:
                    pass

        if entry.get("best_model_physical") is not None:
            record[f"{prefix}_fit_coordinates"] = entry.get("fit_coordinates")
            record[f"{prefix}_best_model_physical"] = repr(
                np.asarray(entry["best_model_physical"], dtype=float).tolist()
            )

        if entry.get("status") == "error":
            record[f"{prefix}_error"] = entry.get("error", "")

    if true_generator_stats is not None:
        for key, value in true_generator_stats.items():
            # Do not store large/non-scalar internals in the parquet row.
            # Keep a compact flux-debug repr because it is useful for checking
            # the zero-point convention.
            if key in {"traceback", "true_vector"}:
                continue
            if key == "true_flux_debug":
                record[f"true_generator_{key}"] = repr(value)
            else:
                record[f"true_generator_{key}"] = value

    if lrt_results is not None:
        for key, value in lrt_results.items():
            if key in {"traceback"}:
                continue
            record[f"lrt_{key}"] = value

        # Convenience aliases without the lrt_ prefix.
        for key in [
            "LRT",
            "LRT_from_nll",
            "delta_chi2_H0_minus_H1",
            "delta_k",
            "p_value_LRT",
            "oracle_LRT_true_vs_H0",
            "delta_chi2_H0_minus_true_generator",
        ]:
            if key in lrt_results:
                record[key] = lrt_results[key]

    if lrt_results_roman is not None:
        for key, value in lrt_results_roman.items():
            if key in {"traceback"}:
                continue
            record[f"lrt_roman_{key}"] = value

        for key in ["LRT", "delta_k", "p_value_LRT"]:
            if key in lrt_results_roman:
                record[f"{key}_roman"] = lrt_results_roman[key]

    return record


def save_multi_fit_summary_parquet(
    i,
    path_to_save_results,
    primary_fit_key,
    multi_fit_results,
    true_generator_stats=None,
    lrt_results=None,
    nset_str="manual",
    extra_metadata=None,
    lrt_results_roman=None,
):
    """Save one multi-fit summary parquet for this simulated event."""

    base_dir = Path(path_to_save_results)
    out_dir = base_dir / "multi_fit"
    out_dir.mkdir(parents=True, exist_ok=True)

    path = out_dir / f"multi_fit_{nset_str}_{i}.parquet"

    record = flatten_multi_fit_results_for_parquet(
        i=i,
        primary_fit_key=primary_fit_key,
        multi_fit_results=multi_fit_results,
        true_generator_stats=true_generator_stats,
        lrt_results=lrt_results,
        extra_metadata=extra_metadata,
        lrt_results_roman=lrt_results_roman,
    )

    pd.DataFrame([record]).to_parquet(
        path,
        engine="pyarrow",
        index=False,
    )

    print(f"→ Guardado multi-fit summary: {path}")

    return path, record
