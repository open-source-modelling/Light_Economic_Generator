"""
Builds the two EIOPA input files of the generator from a monthly EIOPA release.

    python src/import_eiopa.py EIOPA_RFR_20260630.zip

The release is the zip file as downloaded from the EIOPA website. It does not have to be extracted.
"""
import io
import os
import re
import argparse
import zipfile
import numpy as np
import pandas as pd
import read_input
from term_structure import smith_wilson_extrapolate_yield_curve
from validation_tools import SPOT_RATE_MAX_BPS

PARAMETER_ROWS = ["Coupon_freq", "LLP", "Convergence", "UFR", "alpha", "CRA"] # In the order expected by read_input.py
MATURITIES = list(range(1, 151))
RENAMED_COUNTRIES = {"Czechia": "Czech Republic"} # EIOPA changed this name. The files in the folder data use the old one


def read_sheet(release: zipfile.ZipFile, file_ending: str, sheet_name: str) -> pd.DataFrame:
    """Reads one sheet of one Excel file of the release, without interpreting any row as a header."""
    file_names = [name for name in release.namelist() if name.endswith(file_ending)]
    if len(file_names) != 1:
        raise ValueError(f"The release must contain one file with the ending {file_ending}, not {len(file_names)}")
    return pd.read_excel(io.BytesIO(release.read(file_names[0])), sheet_name=sheet_name, header=None)


def read_calibration_vector(sheet: pd.DataFrame, country_code: str) -> pd.DataFrame:
    """The country code is above the calibration vector, and the maturities are one column to the left."""
    positions = np.argwhere(sheet.to_numpy() == country_code)
    if len(positions) != 1:
        raise ValueError(f"The country code {country_code} must be once in the sheet with the calibration vectors, not {len(positions)} times")
    row, column = positions[0]
    vector = sheet.iloc[row + 1:, [column - 1, column]].dropna().astype(float)
    vector.columns = ["Maturities", "Values"]
    vector.index = range(1, len(vector) + 1)
    return vector


def build_input_files(release: zipfile.ZipFile, volatility_adjustment: str) -> tuple:
    """
    Converts the sheets of a release into the layout of the input files.

    Args:
        release (ZipFile): EIOPA release.
        volatility_adjustment (str): "no_VA" or "with_VA", as in the names of the sheets.

    Returns:
        tuple: content of the parameter file and of the curves file, for all countries of the release.
    """
    spot_sheet = read_sheet(release, "_Term_Structures.xlsx", f"RFR_spot_{volatility_adjustment}")
    vector_sheet = read_sheet(release, "_Qb_SW.xlsx", f"SW_Qb_{volatility_adjustment}")

    # The second row has the countries, and the third row the names of the curves (Ex. SI_30_06_2026_SWP_LLP_20_EXT_40_UFR_3.30)
    countries, curve_names = spot_sheet.iloc[1, 2:].dropna(), spot_sheet.iloc[2]
    spot_sheet = spot_sheet.set_index(1) # Names of the parameters, and below them the maturities

    param_columns, curves = {}, {}
    for column, country in countries.items():
        country = RENAMED_COUNTRIES.get(country, country)
        parameters = spot_sheet.loc[PARAMETER_ROWS, column].astype(float)
        vector = read_calibration_vector(vector_sheet, curve_names[column].split("_")[0])
        curves[country] = spot_sheet.loc[MATURITIES, column].astype(float)
        check_curve(country, parameters, vector, curves[country])
        param_columns[f"{country}_Maturities"] = vector["Maturities"]
        param_columns[f"{country}_Values"] = pd.concat([parameters, vector["Values"]])

    longest_vector = max(column.count() for name, column in param_columns.items() if name.endswith("_Maturities"))
    rows = PARAMETER_ROWS + list(range(1, longest_vector + 1))
    param = pd.DataFrame({name: column.reindex(rows) for name, column in param_columns.items()})
    return param.rename_axis("Country"), pd.DataFrame(curves).rename_axis("Country")


def check_curve(country: str, parameters: pd.Series, vector: pd.DataFrame, published: pd.Series) -> None:
    """The Smith-Wilson formula with the imported parameters must lead back to the published spot rates."""
    spot_rates = smith_wilson_extrapolate_yield_curve(np.array(MATURITIES, dtype=float), vector["Maturities"].to_numpy(), vector["Values"].to_numpy(),
                                                      parameters["UFR"] / 100, parameters["alpha"])
    difference = np.max(np.abs(spot_rates - published.to_numpy())) * 1e4
    if not difference < SPOT_RATE_MAX_BPS: # Also true if a rate is missing
        raise ValueError(f"{country}: the parameters do not reproduce the published spot rates. The largest difference is {difference:.3g} bps")


def main(release_file: str, with_va: bool = False) -> None:
    """
    Writes the parameter file and the curves file of a release to the folder "data". Parameters.csv is not changed.

    Args:
        release_file (str): path of the zip file from EIOPA.
        with_va (bool): if True, the curves with the volatility adjustment are used.
    """
    if not zipfile.is_zipfile(release_file):
        raise ValueError(f"{release_file} was not found or is not a zip file. Use the release as downloaded from EIOPA")
    volatility_adjustment = "with_VA" if with_va else "no_VA"
    with zipfile.ZipFile(release_file) as release:
        # The date is only in the names of the files (Ex. EIOPA_RFR_20260630_Term_Structures.xlsx)
        date = re.search(r"(\d{8})_Term_Structures\.xlsx", " ".join(release.namelist()))
        if date is None:
            raise ValueError(f"{release_file} has no file with a name like EIOPA_RFR_20260630_Term_Structures.xlsx")
        param, curves = build_input_files(release, volatility_adjustment)

    param_file, curves_file = [f"{name}_{date[1]}_{volatility_adjustment}.csv" for name in ["Param", "Curves"]]
    param.to_csv(os.path.join(read_input.DATA_FOLDER, param_file))
    curves.to_csv(os.path.join(read_input.DATA_FOLDER, curves_file))
    print(f"Imported and checked {len(curves.columns)} curves. To use them, enter these values in Parameters.csv:\n"
          f"  selected_param_file:  {param_file}\n"
          f"  selected_curves_file: {curves_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Builds the EIOPA input files from a monthly EIOPA release")
    parser.add_argument("release", help="zip file downloaded from EIOPA, Ex. EIOPA_RFR_20260630.zip")
    parser.add_argument("--va", action="store_true", help="use the curves with the volatility adjustment")
    arguments = parser.parse_args()
    main(arguments.release, arguments.va)
