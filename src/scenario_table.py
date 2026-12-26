import pandas as pd


def build_scenario_table(run_name: str, paths: dict, output_type: str) -> pd.DataFrame:
    """
    Builds the output table of one run, with one row per scenario and one column per time step.

    Args:
        run_name (str): name of the run in the output (Ex. "HW-11").
        paths (dict): simulated paths of the model, with the arrays "time", "I" and "M".
        output_type (str): "I" for the index or "D" for the discount factor.

    Returns:
        DataFrame: scenarios, indexed by the name of the run and the scenario number.
    """
    values = paths["I"] if output_type == "I" else paths["M"]
    index = pd.MultiIndex.from_product([[run_name], range(len(values))], names=("Run", "Scenario_number"))
    return pd.DataFrame(values, index=index, columns=paths["time"])
