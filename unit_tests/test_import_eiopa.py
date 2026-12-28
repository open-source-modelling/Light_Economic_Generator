import re
import zipfile
import numpy as np
import pandas as pd
import pytest
import read_input
import import_eiopa

pytest.importorskip("openpyxl")

# A small release with the layout of EIOPA, made from the example files. China has quarterly maturities,
# and EIOPA now writes Czechia, where the example files have Czech Republic.
COUNTRIES = {"Slovenia": ("Slovenia", "SI"), "China": ("China", "CN"), "Czechia": ("Czech Republic", "CZ")}

@pytest.fixture
def example_files():
    return [pd.read_csv(f"{read_input.DATA_FOLDER}/{name}_no_VA.csv", index_col=0) for name in ["Param", "Curves"]]

@pytest.fixture
def write_release(tmp_path, example_files):
    """Function that writes the release to a zip file. The argument change modifies the two sheets before."""
    param, curves = example_files

    def write(change=None):
        spot_sheet = pd.DataFrame(index=range(160), columns=range(2 + len(COUNTRIES)), dtype=object)
        spot_sheet.iloc[3:10, 1] = import_eiopa.PARAMETER_ROWS + ["VA"]
        spot_sheet.iloc[10:, 1] = import_eiopa.MATURITIES
        vector_sheet = pd.DataFrame(index=range(100), columns=range(3 * len(COUNTRIES) + 1), dtype=object)
        for i, (eiopa_name, (name, code)) in enumerate(COUNTRIES.items()):
            spot_sheet.iloc[1:3, 2 + i] = [eiopa_name, f"{code}_31_03_2023_SWP"]
            spot_sheet.iloc[3:9, 2 + i] = param[f"{name}_Values"].iloc[:6].to_numpy()
            spot_sheet.iloc[10:, 2 + i] = curves[name].to_numpy()
            vector = param[[f"{name}_Maturities", f"{name}_Values"]].iloc[6:].dropna().to_numpy()
            vector_sheet.iloc[9, 3 * i + 3] = code
            vector_sheet.iloc[10:10 + len(vector), [3 * i + 2, 3 * i + 3]] = vector
        if change is not None:
            change(spot_sheet, vector_sheet)

        release_file = tmp_path / "EIOPA_RFR_20230331.zip"
        with zipfile.ZipFile(release_file, "w") as release:
            for file_ending, sheet_name, sheet in [("Term_Structures", "RFR_spot", spot_sheet), ("Qb_SW", "SW_Qb", vector_sheet)]:
                excel_file = tmp_path / f"{file_ending}.xlsx"
                with pd.ExcelWriter(excel_file) as writer:
                    for volatility_adjustment in ["no_VA", "with_VA"]:
                        sheet.to_excel(writer, sheet_name=f"{sheet_name}_{volatility_adjustment}", header=False, index=False)
                release.write(excel_file, f"EIOPA_RFR_20230331_{file_ending}.xlsx")
        return str(release_file)
    return write

@pytest.mark.parametrize("with_va, ending", [(False, "no_VA"), (True, "with_VA")])
def test_import_returns_the_published_values(data_folder, write_release, example_files, with_va, ending):
    param, curves = example_files
    import_eiopa.main(write_release(), with_va)
    imported_param = pd.read_csv(data_folder / f"Param_20230331_{ending}.csv", index_col=0)
    imported_curves = pd.read_csv(data_folder / f"Curves_20230331_{ending}.csv", index_col=0)

    assert list(imported_curves.columns) == ["Slovenia", "China", "Czech Republic"]
    assert list(imported_param.index[:6]) == import_eiopa.PARAMETER_ROWS
    for country in imported_curves.columns:
        np.testing.assert_array_equal(imported_curves[country], curves[country])
        columns = [f"{country}_Maturities", f"{country}_Values"]
        np.testing.assert_array_equal(imported_param[columns[1]].iloc[:6], param[columns[1]].iloc[:6])
        np.testing.assert_array_equal(imported_param[columns].iloc[6:].dropna(), param[columns].iloc[6:].dropna())

def test_imported_files_can_be_used_in_a_run(data_folder, write_release):
    expected = read_input.read_model_input(11)[1]
    import_eiopa.main(write_release())
    parameters = pd.read_csv(data_folder / "Parameters.csv", index_col=0)
    parameters["selected_param_file"], parameters["selected_curves_file"] = "Param_20230331_no_VA.csv", "Curves_20230331_no_VA.csv"
    parameters.to_csv(data_folder / "Parameters.csv")

    read_input.validate_model_input(read_input.read_parameters())
    for name, value in read_input.read_model_input(11)[1].items():
        np.testing.assert_array_equal(value, expected[name])

# A release with an error is not imported

def change_vector(spot_sheet, vector_sheet):
    vector_sheet.iloc[12, 3] += 0.1

def remove_rate(spot_sheet, vector_sheet):
    spot_sheet.iloc[50, 2] = np.nan

def remove_code(spot_sheet, vector_sheet):
    vector_sheet.iloc[9, 3] = np.nan

@pytest.mark.parametrize("change, message", [
    (change_vector, "Slovenia: the parameters do not reproduce the published spot rates"),
    (remove_rate, "Slovenia: the parameters do not reproduce the published spot rates"),
    (remove_code, "The country code SI must be once in the sheet")])
def test_wrong_release_is_not_imported(data_folder, write_release, change, message):
    with pytest.raises(ValueError, match=re.escape(message)):
        import_eiopa.main(write_release(change))
    assert not list(data_folder.glob("*_20230331_*.csv"))

def test_file_must_be_a_release(tmp_path):
    with pytest.raises(ValueError, match="was not found or is not a zip file"):
        import_eiopa.main(str(tmp_path / "missing.zip"))
    with zipfile.ZipFile(tmp_path / "other.zip", "w") as other:
        other.writestr("readme.txt", "")
    with pytest.raises(ValueError, match="has no file with a name like"):
        import_eiopa.main(str(tmp_path / "other.zip"))
