import numpy as np
import pandas as pd
import pytest
import calibrate
import calibration
import read_input
from calibration import calibrate_hull_white, calculate_monthly_changes, calculate_spot_rate_volatility, calculate_yearly_volatility, find_curve_month, fit_hull_white, read_curve_history
from closed_formulas import build_rate_model, calculate_log_bond_price
from hull_white import calculate_hull_white_paths

MATURITIES = np.array([5, 7, 10, 15, 20])

def read_published_curves():
    return pd.read_csv(read_input.DATA_FOLDER + "/Curves_no_VA.csv", index_col=0)

def calibrate_country(country, last_liquid_point=20, **options):
    return calibrate_hull_white("HW-1", country, read_published_curves()[country], last_liquid_point, **options)

# Fit

@pytest.mark.parametrize("a, sigma", [(0.001, 0.007), (0.05, 0.008), (0.3, 0.02)])
def test_fit_recovers_exact_parameters(a, sigma):
    observed = calculate_spot_rate_volatility(a, sigma, MATURITIES)
    fitted_a, fitted_sigma, errors = fit_hull_white(observed, MATURITIES, calibration.MEAN_REVERSION_GRID)
    assert fitted_a == pytest.approx(a)
    assert fitted_sigma == pytest.approx(sigma)
    assert np.min(errors) < 1e-12

def test_fit_is_the_least_squares_solution():
    # No other pair (a, sigma) near the result has a smaller error, also if the data does not follow the model
    observed = np.array([0.0081, 0.0083, 0.0083, 0.0081, 0.0077])
    a, sigma, errors = fit_hull_white(observed, MATURITIES, calibration.MEAN_REVERSION_GRID)
    error = lambda a, sigma: np.sqrt(np.mean((calculate_spot_rate_volatility(a, sigma, MATURITIES) - observed)**2))
    assert np.min(errors) == pytest.approx(error(a, sigma))
    assert all(error(a + da, sigma * factor) > error(a, sigma) for da, factor in [(0.001, 1), (-0.001, 1), (0, 1.001), (0, 0.999)])

def test_calibration_recovers_parameters_of_simulated_scenarios(non_flat_curve):
    # The yield curve in every month of one Hull-White scenario from the generator. The estimate of sigma
    # from 1200 months has a relative standard error of 1/sqrt(2 * 1200) = 2%
    a, sigma = 0.05, 0.008
    paths = calculate_hull_white_paths(20, 1200, 100, non_flat_curve["price"], a, sigma, 0.01, rng=0)
    model = build_rate_model({"run_type": "HW", "a": a, "sigma": sigma, "tolerance": 0.01}, non_flat_curve["price"])
    spot_rates = np.stack([-calculate_log_bond_price(model, paths["time"], tau, paths["R"][:1])[0] / tau for tau in MATURITIES], axis=1)
    observed = calculate_yearly_volatility(np.diff(spot_rates, axis=0))
    fitted_a, fitted_sigma, _ = fit_hull_white(observed, MATURITIES, calibration.MEAN_REVERSION_GRID)
    assert fitted_a == pytest.approx(a, abs=0.002)
    assert fitted_sigma == pytest.approx(sigma, rel=4.5 * 0.02)

# History

def test_history_contains_the_published_curves():
    # The example curves are the curves of 30 November 2026
    curves = read_published_curves()
    for country in curves.columns:
        assert find_curve_month(read_curve_history(country), curves[country]) == pd.Period("2026-11"), country

def test_curve_month_is_found_with_calculated_spot_rates(data_folder, monkeypatch, tmp_path):
    # The command calculates the spot rates from the parameter file, for every country of the example files
    monkeypatch.setattr(calibrate, "REPOSITORY_ROOT", str(tmp_path))
    monkeypatch.setattr(calibrate, "write_calibration_report", lambda *arguments: None)
    months = {}
    def find_month(name, country, spot_rates, *arguments):
        months[country] = str(find_curve_month(read_curve_history(country), spot_rates))
        return calibrate_hull_white(name, "Slovenia", read_published_curves()["Slovenia"], 20)
    monkeypatch.setattr(calibrate, "calibrate_hull_white", find_month)
    parameters = pd.read_csv(data_folder / "Parameters.csv", index_col=0).loc[[11]].drop(columns="selected_curves_file")
    countries = list(read_published_curves().columns)
    parameters = pd.concat([parameters.assign(Country=country, seed=i) for i, country in enumerate(countries)])
    parameters.index = pd.RangeIndex(len(countries), name="Calibration_ID")
    parameters.to_csv(data_folder / "Parameters.csv")
    calibrate.main()
    assert months == {country: "2026-11" for country in countries}

def test_change_over_a_missing_month_is_left_out():
    history = pd.DataFrame({10: [0.01, 0.02, 0.05, 0.06]}, index=pd.PeriodIndex(["2020-01", "2020-02", "2020-04", "2020-05"], freq="M"))
    changes = calculate_monthly_changes(history)
    assert list(changes.index.astype(str)) == ["2020-02", "2020-05"]
    assert changes[10].to_numpy() == pytest.approx([np.log(1.02 / 1.01), np.log(1.06 / 1.05)])

# Calibration

def test_calibration_of_the_example_run():
    result = calibrate_country("Slovenia")
    # The history has no curves for August to October 2026, so 4 of the 60 monthly changes are missing
    assert (str(result.dates[0]), str(result.dates[-1]), len(result.dates)) == ("2021-12", "2026-07", 56)
    assert list(result.maturities) == [5, 7, 10, 15, 20]
    assert np.max(np.abs(result.fitted - result.observed)) < 3e-4
    assert result.a_range[0] <= result.a <= result.a_range[1]
    assert result.sigma_range[0] <= result.sigma <= result.sigma_range[1]
    assert result.warnings == ["The history has only 56 of the 60 monthly changes of the chosen period."]

def test_fixed_mean_reversion():
    result = calibrate_country("Slovenia", fixed_a=0.05)
    shape = calculate_spot_rate_volatility(0.05, 1.0, MATURITIES)
    assert result.a == 0.05
    assert result.sigma == pytest.approx(np.linalg.lstsq(shape[:, np.newaxis], result.observed, rcond=None)[0][0])

def test_extrapolated_maturities_are_not_used():
    assert list(calibrate_country("Iceland", last_liquid_point=9).maturities) == [5, 7]
    with pytest.raises(ValueError, match="too short to estimate a"):
        calibrate_country("Iceland", last_liquid_point=5)

@pytest.mark.parametrize("country, options, message", [
    ("Croatia", {}, "2023-01 is far larger"),                      # Croatia adopted the euro
    ("Slovenia", {"end": "2021-12", "years": 3}, "lowest value"),
    ("Slovenia", {"end": "2022-12"}, "curve of the run is from 2026-11"),
    ("Slovenia", {"years": 2}, "Only 20 monthly changes"),
    ("Slovenia", {"years": 20}, "only 139 of the 240")])
def test_warnings(country, options, message):
    assert any(message in warning for warning in calibrate_country(country, **options).warnings)

def test_unknown_curve_gives_a_warning():
    result = calibrate_hull_white("HW-1", "Slovenia", read_published_curves()["Slovenia"] + 0.001, 20)
    assert any("its date is unknown" in warning for warning in result.warnings)

@pytest.mark.parametrize("country, options, message", [
    ("Atlantis", {}, "is not in Curves_history_no_VA.csv"),
    ("Slovenia", {"end": "March"}, "must have the form 2023-03"),
    ("Slovenia", {"end": "2013-12"}, "has no curve for Slovenia"),
    ("Slovenia", {"end": "2015-06"}, "only 6 monthly changes")])
def test_invalid_input(country, options, message):
    with pytest.raises(ValueError, match=message):
        calibrate_hull_white("HW-1", country, read_published_curves()["Slovenia"], 20, **options)

# Command

def test_command_writes_report_and_keeps_parameters(data_folder, tmp_path, monkeypatch):
    monkeypatch.setattr(calibrate, "REPOSITORY_ROOT", str(tmp_path))
    before = (data_folder / "Parameters.csv").read_bytes()
    calibrate.main()
    report = (tmp_path / "output" / "calibration_report.html").read_text(encoding="utf-8")
    assert "HW-11, Slovenia" in report and "Not market consistent" in report
    assert (data_folder / "Parameters.csv").read_bytes() == before

def test_command_needs_a_hull_white_run(data_folder):
    parameters = pd.read_csv(data_folder / "Parameters.csv", index_col=0)
    parameters[parameters["model"] != "HW"].to_csv(data_folder / "Parameters.csv")
    with pytest.raises(ValueError, match="no Hull-White run"):
        calibrate.main()

@pytest.mark.parametrize("options", [{"years": 0}, {"fixed_a": 0}, {"fixed_a": -0.1}, {"fixed_a": 2}])
def test_command_checks_its_options(options):
    with pytest.raises(ValueError):
        calibrate.main(**options)
