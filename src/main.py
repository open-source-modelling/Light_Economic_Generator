import os
import argparse
import numpy as np
import pandas as pd
from read_input import read_parameters, read_model_input, validate_model_input, REPOSITORY_ROOT
from term_structure import calculate_zero_coupon_price
from black_scholes import set_up_black_scholes
from vasicek import set_up_vasicek
from hull_white import set_up_hull_white

def main(validate: bool = False) -> None:
    """
    Simulates all rows of Parameters.csv and writes the scenarios to output/run.csv.

    Args:
        validate (bool): if True, the scenarios are also validated and the results are written
            to output/validation_report.html. The scenarios are the same with and without it.
    """
    param_raw = read_parameters()

    # All runs are checked before the first simulation starts.
    validate_model_input(param_raw)
    if validate:
        # Imported here because only the report needs matplotlib
        from validation_report import write_validation_report
        from validation_tools import MINIMUM_PATHS
        if param_raw["NoOfPaths"].min() < MINIMUM_PATHS:
            raise ValueError(f"The validation report needs at least {MINIMUM_PATHS} scenarios (NoOfPaths) in every row of Parameters.csv")

    # The output is written to the folder "output" in the root folder of the repository.
    output_folder = os.path.join(REPOSITORY_ROOT, "output")
    os.makedirs(output_folder, exist_ok=True)
    output_file = os.path.join(output_folder, "run.csv")
    try:
        open(output_file, "a").close() # Checks that the file can be written, without changing it
    except (PermissionError, IsADirectoryError): # A folder with this name gives the second error on Linux
        raise PermissionError(f"Cannot write to {output_file}. Close the file if it is open in another program (Ex. Excel)") from None

    runs = []
    model_inputs = []

    for run_id in param_raw.index:
        print(f"Simulating run {run_id} ...")
        [modeling_parameters, curve_parameters] = read_model_input(run_id)
        if validate and modeling_parameters["seed"] is None:
            # The validation repeats the simulation, so a blank seed is replaced by a random one
            modeling_parameters["seed"] = int(np.random.default_rng().integers(2**31))
        model_inputs.append([modeling_parameters, curve_parameters])
    
        zero_coupon_price = lambda t: calculate_zero_coupon_price(t, curve_parameters["target_maturities"], curve_parameters["calibration_vector"], curve_parameters["ultimate_forward_rate"], curve_parameters["convergence_speed"] )
        if modeling_parameters["run_type"] == "HW":
            run = set_up_hull_white(run_id, modeling_parameters, zero_coupon_price)        
        elif modeling_parameters["run_type"] == "BS":
            run = set_up_black_scholes(run_id, modeling_parameters, zero_coupon_price)
        elif modeling_parameters["run_type"] == "V":
            run = set_up_vasicek(run_id, modeling_parameters, zero_coupon_price)
        else:
            raise ValueError("Model type not available")

        runs.append(run)

    print("Writing the output file ...")
    scenarios = pd.concat(runs)
    scenarios.to_csv(output_file)
    print(f"Finished. The scenarios are in {output_file}")

    if validate:
        write_validation_report(param_raw, model_inputs, scenarios, output_file, os.path.join(output_folder, "validation_report.html"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generates economic scenarios for all rows of data/Parameters.csv")
    parser.add_argument("--validate", action="store_true", help="also write a validation report to output/validation_report.html")
    main(validate=parser.parse_args().validate)
