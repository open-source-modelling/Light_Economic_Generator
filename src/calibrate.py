import os
import argparse
import numpy as np
import pandas as pd
from read_input import read_parameters, read_model_input, validate_model_input, REPOSITORY_ROOT
from term_structure import smith_wilson_extrapolate_yield_curve
from calibration import calibrate_hull_white
from calibration_report import write_calibration_report

def main(years: int = 5, end: str | None = None, fixed_a: float | None = None) -> None:
    """
    Estimates a and sigma for all Hull-White rows of Parameters.csv from past EIOPA curves, and writes
    the results to output/calibration_report.html. Parameters.csv is not changed.

    Args:
        years (int): length of the history in years.
        end (str): last month of the history, Ex. "2023-03". By default, the month of the curve of the run.
        fixed_a (float): mean reversion speed chosen by the user. Only sigma is then estimated.
    """
    if years < 1:
        raise ValueError("The number of years must be at least 1")
    if fixed_a is not None and not 0 < fixed_a <= 1:
        raise ValueError("The mean reversion speed a must be above 0 and at most 1")

    param_raw = read_parameters()
    validate_model_input(param_raw)
    run_ids = param_raw.index[param_raw["model"] == "HW"]
    if len(run_ids) == 0:
        raise ValueError("Parameters.csv has no Hull-White run (model HW). Only this model can be calibrated")

    calibrations, model_inputs = [], []
    for run_id in run_ids:
        [modeling_parameters, curve_parameters] = read_model_input(run_id)
        country = param_raw["Country"][run_id]
        maturities = np.arange(1, 151)
        spot_rates = smith_wilson_extrapolate_yield_curve(maturities, curve_parameters["target_maturities"], curve_parameters["calibration_vector"],
                                                          curve_parameters["ultimate_forward_rate"], curve_parameters["convergence_speed"])
        # The Smith-Wilson calibration ends at the last maturity with market data
        calibration = calibrate_hull_white(f"HW-{run_id}", country, pd.Series(spot_rates, index=maturities), max(curve_parameters["target_maturities"]), years, end, fixed_a)
        calibrations.append(calibration)
        model_inputs.append([modeling_parameters, curve_parameters])

        print(f"{calibration.name}, {country}, {calibration.dates[0]} to {calibration.dates[-1]}: "
              f"a = {calibration.a:.3f}, sigma = {calibration.sigma:.4f} (now a = {modeling_parameters['a']:g}, sigma = {modeling_parameters['sigma']:g})")
        for warning in calibration.warnings:
            print(f"  Warning: {warning}")

    output_folder = os.path.join(REPOSITORY_ROOT, "output")
    os.makedirs(output_folder, exist_ok=True)
    report_file = os.path.join(output_folder, "calibration_report.html")
    write_calibration_report(calibrations, model_inputs, report_file)
    print(f"Parameters.csv was not changed. The report is in {report_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Estimates a and sigma of the Hull-White model from past EIOPA curves")
    parser.add_argument("--years", type=int, default=5, help="length of the history in years (default: 5)")
    parser.add_argument("--end", help="last month of the history, Ex. 2023-03 (default: the month of the curve of the run)")
    parser.add_argument("--a", type=float, help="mean reversion speed chosen by you. Only sigma is then estimated")
    arguments = parser.parse_args()
    main(arguments.years, arguments.end, arguments.a)
