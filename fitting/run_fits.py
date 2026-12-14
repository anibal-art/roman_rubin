"""Run the pyLIMA fits of one simulated event.

* run_all_fits: Roman+Rubin fit and Roman-only fit (fit_lc.fit_rubin_roman),
  plus the chi2 of the true model on the Roman data.
* run_multiple_named_fits: several named fit specs on the same data.
"""

from fit_lc import fit_rubin_roman
from fitting.fit_inputs import resolve_fit_options
from fitting.fit_inputs import validate_event_coordinates
from fitting.likelihood import true_photometric_chi2_for_telescope
from fitting.multi_fit import _fit_entry_error
from fitting.multi_fit import _fit_entry_from_objects
from fitting.multi_fit import merge_restart_entry
from fitting.multi_fit import restart_guess_from_entry
from pathlib import Path


def run_all_fits(
    Source,
    pyLIMA_parameters,
    path_to_save_fit,
    path_ephemerides,
    model,
    algo,
    origin,
    rango,
    lc_to_fit,
    use_roman=True,
    use_rubin=True,
    fit_model=None,
    fit_parallax=None,
    fit_defaults=None,
    fit_bounds=None,
    initial_guess=None,
    event_ra=None,
    event_dec=None,
    random_state=None,
    optimizer_options=None,
    true_model=None,
    fit_coordinates=None,
    flux_method=None,
):
    """
    Run Roman+Rubin/Rubin-only and optional Roman-only fits.

    Uses a deterministic random_state (defaulting to Source) and the same
    event_ra/event_dec geometry used for parallax fits.
    """

    model, fit_model, fit_parallax = resolve_fit_options(
        model,
        fit_model=fit_model,
        fit_parallax=fit_parallax,
        default_fit_parallax=True,
    )

    if (event_ra is None) != (event_dec is None):
        raise ValueError(
            "event_ra y event_dec deben pasarse juntos o ambos ser None."
        )

    if random_state is None:
        try:
            random_state = int(Source)
        except Exception:
            random_state = None

    lc_W149 = lc_to_fit["W149"] if use_roman else []

    lc_u = lc_to_fit["u"] if use_rubin else []
    lc_g = lc_to_fit["g"] if use_rubin else []
    lc_r = lc_to_fit["r"] if use_rubin else []
    lc_i = lc_to_fit["i"] if use_rubin else []
    lc_z = lc_to_fit["z"] if use_rubin else []
    lc_y = lc_to_fit["y"] if use_rubin else []

    n_rubin_fit_points = sum(
        len(lc) if lc is not None else 0
        for lc in (lc_u, lc_g, lc_r, lc_i, lc_z, lc_y)
    )

    if use_rubin and n_rubin_fit_points == 0:
        # Without Rubin points the Roman+Rubin fit would repeat the
        # Roman-only fit on the same data: it is not run.
        print("[run_all_fits] Roman+Rubin fit skipped: no Rubin data (0 points)")
        fit_rr, event_fit_rr, pyLIMAmodel_rr = None, None, None

    else:
        print("Start the fit using active telescopes:")
        print(
            f"[run_all_fits] sim_model={model}, "
            f"fit_model={fit_model}, "
            f"fit_parallax={fit_parallax}, "
            f"event_ra={event_ra}, event_dec={event_dec}, "
            f"random_state={random_state}, "
            f"initial_guess={initial_guess!r}"
        )

        fit_rr, event_fit_rr, pyLIMAmodel_rr = fit_rubin_roman(
            Source,
            pyLIMA_parameters,
            path_to_save_fit,
            path_ephemerides,
            model,
            algo,
            origin,
            rango,
            lc_W149,
            lc_u,
            lc_g,
            lc_r,
            lc_i,
            lc_z,
            lc_y,
            fit_model=fit_model,
            fit_parallax=fit_parallax,
            fit_defaults=fit_defaults,
            fit_bounds=fit_bounds,
            initial_guess=initial_guess,
            event_ra=event_ra,
            event_dec=event_dec,
            random_state=random_state,
            optimizer_options=optimizer_options,
            fit_coordinates=fit_coordinates,
            flux_method=flux_method,
        )

    fit_roman = None
    event_fit_roman = None
    pyLIMAmodel_roman = None

    if use_roman and len(lc_to_fit.get("W149", [])) != 0:

        # ========================================================
        # True-model chi2 on exactly the Roman data
        # ========================================================

        roman_true_info = None

        if true_model is not None:

            roman_true_info = true_photometric_chi2_for_telescope(
                true_model,
                pyLIMA_parameters,
                telescope_name="W149",
            )

            if (
                roman_true_info["n_data_true"]
                != len(lc_to_fit["W149"])
            ):
                raise RuntimeError(
                    "Roman true-chi2 data count does not match "
                    "Roman fit data count: "
                    f'{roman_true_info["n_data_true"]} vs '
                    f'{len(lc_to_fit["W149"])}'
                )

            print(
                "[pyLIMA chi2_true Roman] "
                f'chi2={roman_true_info["chi2_true"]:.6f}, '
                f'N={roman_true_info["n_data_true"]}, '
                f'chi2/N='
                f'{roman_true_info["chi2_true"] / roman_true_info["n_data_true"]:.6f}'
            )

        print("Start the fit using only the Roman data:")

        roman_random_state = None
        if random_state is not None:
            try:
                roman_random_state = int(random_state) + 1
            except Exception:
                roman_random_state = random_state

        fit_roman, event_fit_roman, pyLIMAmodel_roman = fit_rubin_roman(
            Source,
            pyLIMA_parameters,
            path_to_save_fit,
            path_ephemerides,
            model,
            algo,
            origin,
            rango,
            lc_to_fit["W149"],
            [],
            [],
            [],
            [],
            [],
            [],
            fit_model=fit_model,
            fit_parallax=fit_parallax,
            fit_defaults=fit_defaults,
            fit_bounds=fit_bounds,
            initial_guess=initial_guess,
            event_ra=event_ra,
            event_dec=event_dec,
            random_state=roman_random_state,
            optimizer_options=optimizer_options,
            fit_coordinates=fit_coordinates,
            flux_method=flux_method,
        )

        if roman_true_info is not None:
            fit_roman.fit_results["chi2_true_roman"] = (
                roman_true_info["chi2_true"]
            )
            fit_roman.fit_results["n_data_true_roman"] = (
                roman_true_info["n_data_true"]
            )

    else:
        print("Roman-only fit skipped because Roman is off or has no data.")

    return (
        fit_rr,
        event_fit_rr,
        pyLIMAmodel_rr,
        fit_roman,
        event_fit_roman,
        pyLIMAmodel_roman,
    )


def run_multiple_named_fits(
    Source,
    pyLIMA_parameters,
    path_to_save_fit,
    path_ephemerides,
    model,
    algo,
    origin,
    rango,
    lc_to_fit,
    fit_specs,
    use_roman=True,
    use_rubin=True,
    event_ra=None,
    event_dec=None,
    existing_results=None,
    random_state_base=None,
    optimizer_options=None,
):
    """
    Run multiple named fits on the same ``lc_to_fit`` dictionary.

    Parameters
    ----------
    existing_results : dict or None
        Optional precomputed entries, for example the primary fit already run
        by sim_fit(). Keys present here are not refit.
    """

    if existing_results is None:
        results = {}
    else:
        results = dict(existing_results)

    if random_state_base is None:
        try:
            random_state_base = int(Source)
        except Exception:
            random_state_base = None

    Path(path_to_save_fit).mkdir(parents=True, exist_ok=True)

    def _run_named_fit(
        fit_key,
        spec,
        random_state,
        initial_guess,
        save_dir,
        label,
    ):
        """One named fit (Roman+Rubin and Roman-only) -> standard entry."""
        print("=" * 80)
        print(f"[multi-fit] START {label}")
        print(
            f"[multi-fit] model={spec.get('model', None)}, "
            f"parallax={spec.get('parallax', None)}, "
            f"random_state={random_state}, "
            f"initial_guess={initial_guess!r}, "
            f"coordinates={spec.get('coordinates', None)!r}, "
            f"flux_method={spec.get('flux_method', None)!r}"
        )
        print("=" * 80)

        try:
            (
                fit_rr,
                event_fit_rr,
                pyLIMAmodel_rr,
                fit_roman,
                event_fit_roman,
                pyLIMAmodel_roman,
            ) = run_all_fits(
                Source,
                pyLIMA_parameters,
                str(save_dir),
                path_ephemerides,
                model,
                algo,
                origin,
                rango,
                lc_to_fit,
                use_roman=use_roman,
                use_rubin=use_rubin,
                fit_model=spec.get("model", None),
                fit_parallax=spec.get("parallax", None),
                fit_defaults=spec.get("defaults", None),
                fit_bounds=spec.get("bounds", None),
                initial_guess=initial_guess,
                optimizer_options=optimizer_options,
                event_ra=event_ra,
                event_dec=event_dec,
                random_state=random_state,
                fit_coordinates=spec.get("coordinates", None),
                flux_method=spec.get("flux_method", None),
            )

            # Without Rubin data there is no Roman+Rubin fit.
            if pyLIMAmodel_rr is not None:
                validate_event_coordinates(
                    pyLIMAmodel_rr,
                    event_ra,
                    event_dec,
                    label=f"{fit_key} Rubin+Roman/Rubin fit",
                )

            if pyLIMAmodel_roman is not None:
                validate_event_coordinates(
                    pyLIMAmodel_roman,
                    event_ra,
                    event_dec,
                    label=f"{fit_key} Roman-only fit",
                )

            return _fit_entry_from_objects(
                fit_key=fit_key,
                spec=spec,
                fit_rr=fit_rr,
                event_fit_rr=event_fit_rr,
                pyLIMAmodel_rr=pyLIMAmodel_rr,
                fit_roman=fit_roman,
                event_fit_roman=event_fit_roman,
                pyLIMAmodel_roman=pyLIMAmodel_roman,
            )

        except Exception as error:
            print(
                f"[multi-fit] ERROR in {label}: {repr(error)}",
                flush=True,
            )
            return _fit_entry_error(
                fit_key=fit_key,
                spec=spec,
                error=error,
            )

    def _random_state(k, offset=0):
        if random_state_base is None:
            return None
        return int(random_state_base) + 1000 * (k + 1) + offset

    for k, (fit_key, spec) in enumerate(fit_specs.items()):

        if fit_key in results:
            print(f"[multi-fit] {fit_key} already exists; skipping refit.")
            continue

        results[fit_key] = _run_named_fit(
            fit_key,
            spec,
            random_state=_random_state(k),
            initial_guess=spec.get("initial_guess", None),
            save_dir=path_to_save_fit,
            label=f"{fit_key}: {spec.get('label', fit_key)}",
        )

    # Restarts (spec keys restart_from / restart_fill): the fit is run again
    # from the best-fit values of restart_from and, per data set, the lower
    # chi2 is kept. Restart fits are saved in a subfolder so they do not
    # overwrite the files of the original fit. Primary fits from sim_fit are
    # restarted too.
    for k, (fit_key, spec) in enumerate(fit_specs.items()):

        source_key = spec.get("restart_from", None)

        if source_key is None:
            continue

        entry = results.get(fit_key, None)
        source_entry = results.get(source_key, None)

        if (
            entry is None
            or source_entry is None
            or entry.get("status") != "fitted"
            or source_entry.get("status") != "fitted"
        ):
            print(
                f"[multi-fit] restart of {fit_key} from {source_key} skipped: "
                "one of the two fits is missing or failed."
            )
            continue

        try:
            guess = restart_guess_from_entry(
                source_entry,
                spec.get("restart_fill", None),
            )
        except Exception as error:
            results[fit_key] = dict(entry, restart_error=repr(error))
            continue

        restart_dir = Path(path_to_save_fit) / f"restart_{fit_key}"
        restart_dir.mkdir(parents=True, exist_ok=True)

        restart_entry = _run_named_fit(
            fit_key,
            spec,
            random_state=_random_state(k, offset=500),
            initial_guess=guess,
            save_dir=restart_dir,
            label=f"{fit_key} restart from {source_key}",
        )

        if restart_entry.get("status") != "fitted":
            results[fit_key] = dict(
                entry,
                restart_error=restart_entry.get("error", "restart failed"),
            )
            continue

        results[fit_key] = merge_restart_entry(entry, restart_entry)

    return results
