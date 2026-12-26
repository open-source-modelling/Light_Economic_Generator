import os
import pandas as pd
from read_input import read_parameters, read_model_input, validate_model_input, REPOSITORY_ROOT
from term_structure import calculate_zero_coupon_price
from black_scholes import set_up_black_scholes
from vasicek import set_up_vasicek
from hull_white import set_up_hull_white

def main() -> None:
    param_raw = read_parameters()

    # All runs are checked before the first simulation starts.
    validate_model_input(param_raw)

    # The output is written to the folder "output" in the root folder of the repository.
    output_folder = os.path.join(REPOSITORY_ROOT, "output")
    os.makedirs(output_folder, exist_ok=True)
    output_file = os.path.join(output_folder, "run.csv")
    try:
        open(output_file, "a").close() # Checks that the file can be written, without changing it
    except PermissionError:
        raise PermissionError(f"Cannot write to {output_file}. Close the file if it is open in another program (Ex. Excel)") from None

    runs = []

    for run_id in param_raw.index:
        print(f"Simulating run {run_id} ...")
        [modeling_parameters, curve_parameters] = read_model_input(run_id)
    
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
    pd.concat(runs).to_csv(output_file)
    print(f"Finished. The scenarios are in {output_file}")


if __name__ == "__main__":
    main()
