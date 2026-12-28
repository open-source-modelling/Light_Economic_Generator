"""
Connects the web page to the model code in the folder "src". It runs inside the browser.
"""
import json
import os
import numpy as np
from read_input import DATA_FOLDER, read_parameters, read_model_input, validate_model_input
from term_structure import calculate_zero_coupon_price
from closed_formulas import build_rate_model
from hull_white import set_up_hull_white
from vasicek import set_up_vasicek
from black_scholes import set_up_black_scholes

OUTPUT_FILE = "run.csv"
ROWS_PER_PART = 5000 # run.csv is written in parts with this number of scenarios
CHART_POINTS = 100 # The charts do not need every time step
SHOWN_SCENARIOS = 15
SET_UP_MODEL = {"HW": set_up_hull_white, "V": set_up_vasicek, "BS": set_up_black_scholes}

scenarios = None # Output table of the last run


def simulate(parameters_csv: str) -> str:
    """
    Runs the single row of a Parameters.csv, with the same steps as src/main.py.

    Args:
        parameters_csv (str): content of Parameters.csv.

    Returns:
        str: the values shown in the charts, as JSON.
    """
    global scenarios
    scenarios = None # Frees the memory of the previous run
    with open(os.path.join(DATA_FOLDER, "Parameters.csv"), "w", encoding="utf-8") as file:
        file.write(parameters_csv)

    parameters = read_parameters()
    validate_model_input(parameters)
    run_id = parameters.index[0]
    [modeling_parameters, curve] = read_model_input(run_id)
    zero_coupon_price = lambda t: calculate_zero_coupon_price(t, curve["target_maturities"], curve["calibration_vector"], curve["ultimate_forward_rate"], curve["convergence_speed"])
    scenarios = SET_UP_MODEL[modeling_parameters["run_type"]](run_id, modeling_parameters, zero_coupon_price)
    return json.dumps(summarise(modeling_parameters, zero_coupon_price))


def summarise(modeling_parameters: dict, zero_coupon_price: callable) -> dict:
    """Calculates the values shown in the charts from the output table."""
    last = scenarios.shape[1] - 1
    columns = np.unique(np.linspace(0, last, min(last, CHART_POINTS) + 1).round().astype(int))
    time = scenarios.columns.to_numpy(dtype=float)[columns]
    values = scenarios.to_numpy()[:, columns]
    low, median, high = np.percentile(values, [5, 50, 95], axis=0)
    return {"time": time.tolist(), "low": low.tolist(), "median": median.tolist(), "high": high.tolist(),
            "examples": values[:SHOWN_SCENARIOS].tolist(),
            "check": check_average(modeling_parameters, zero_coupon_price, time[1:], values[:, 1:]),
            "volatility": compare_volatility(modeling_parameters, zero_coupon_price, time, values)}


def check_average(modeling_parameters: dict, zero_coupon_price: callable, time: np.ndarray, values: np.ndarray) -> dict:
    """
    Compares the average of the scenarios with its expected value, at the times after 0:
     - Black-Scholes index: the average discounted index is 1.
     - All others: the average discount factor is the price of a zero-coupon bond, shown as a spot rate.
       For Vasicek, this price follows from the parameters of the model and not from the input curve.
    """
    model, output_type = modeling_parameters["run_type"], modeling_parameters["curve_type"]
    if model == "BS" and output_type == "I":
        return {"time": time.tolist(), "simulated": (zero_coupon_price(time) * values.mean(axis=0)).tolist(),
                "expected": [1.0] * len(time)}

    spot_rate = lambda price: (price ** (-1 / time) - 1).tolist()
    check = {"time": time.tolist(), "simulated": spot_rate(np.mean(values if output_type == "D" else 1 / values, axis=0)),
             "input_curve": spot_rate(zero_coupon_price(time))}
    if model == "V":
        check["expected"] = spot_rate(build_rate_model(modeling_parameters, zero_coupon_price)["price"](time))
    return check


def compare_volatility(modeling_parameters: dict, zero_coupon_price: callable, time: np.ndarray, values: np.ndarray) -> dict:
    """
    Compares the volatility of the scenarios with its closed formula. The volatility at time t is the
    standard deviation of the logarithm of the output. It is the same for the index and the discount factor:
     - Black-Scholes index: sigma sqrt(t).
     - Hull-White and Vasicek: the standard deviation of the integral of the short rate over [0, t].
    """
    if modeling_parameters["run_type"] == "BS":
        if modeling_parameters["curve_type"] == "D":
            return None # The discount factor is not random
        theoretical = modeling_parameters["sigma"] * np.sqrt(time)
    else:
        theoretical = np.sqrt(build_rate_model(modeling_parameters, zero_coupon_price)["integral_variance"](time))
    return {"theoretical": theoretical.tolist(), "simulated": np.std(np.log(values), axis=0, ddof=1).tolist()}


def write_output(first_row: int) -> str:
    """
    Writes the next ROWS_PER_PART scenarios of the last run, in the same format as src/main.py. The parts
    together are run.csv. In one piece, the file of a large run would not fit in the memory of the browser.
    """
    part = scenarios.iloc[first_row:first_row + ROWS_PER_PART]
    part.to_csv(OUTPUT_FILE, header=first_row == 0)
    return OUTPUT_FILE
