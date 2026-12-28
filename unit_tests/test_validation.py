import re
import numpy as np
import pandas as pd
import pytest
import closed_formulas
import main
import validation_tests
import validation_tools
from read_input import read_parameters, read_model_input
from scenario_table import build_scenario_table
from term_structure import calculate_zero_coupon_price

RUN_IDS = {"HW": 11, "BS": 22, "V": 33}
NUM_PATHS = 2000

@pytest.fixture
def validate(monkeypatch):
    """
    Function that validates one run of the example input with fewer scenarios. The argument change
    modifies the simulated paths, to imitate an error in the generator. The table is built from the
    modified paths, so the error can only be found by the tests of the model itself.
    """
    original_simulate = validation_tools.simulate

    def run(model, change=None, **parameters):
        run_id = RUN_IDS[model]
        [modeling_parameters, curve_parameters] = read_model_input(run_id)
        modeling_parameters.update({"num_paths": NUM_PATHS, "num_steps": 120, **parameters})
        zero_coupon_price = lambda t: calculate_zero_coupon_price(t, curve_parameters["target_maturities"], curve_parameters["calibration_vector"],
                                                                  curve_parameters["ultimate_forward_rate"], curve_parameters["convergence_speed"])

        def simulate(simulated_parameters, zero_coupon_price):
            paths = original_simulate(simulated_parameters, zero_coupon_price)
            return change(paths) if change is not None and simulated_parameters["sigma"] > 0 else paths

        monkeypatch.setattr(validation_tools, "simulate", simulate)
        table = build_scenario_table(f"{model}-{run_id}", simulate(modeling_parameters, zero_coupon_price), modeling_parameters["curve_type"])
        return validation_tests.validate_run(run_id, read_parameters().loc[run_id], modeling_parameters, curve_parameters, table)
    return run

def names_with_status(validation, status):
    return [result.name for result in validation["results"] if result.status == status]

# Correct scenarios pass

@pytest.mark.parametrize("model", ["HW", "BS", "V"])
@pytest.mark.parametrize("curve_type", ["I", "D"])
def test_correct_scenarios_pass(validate, model, curve_type):
    assert names_with_status(validate(model, curve_type=curve_type), "FAIL") == []

@pytest.mark.parametrize("model", ["HW", "BS", "V"])
@pytest.mark.parametrize("num_steps, end_time", [(1, 1), (6, 0.5), (7, 10)])
def test_unusual_time_grids(validate, model, num_steps, end_time):
    assert names_with_status(validate(model, num_steps=num_steps, end_time=end_time), "FAIL") == []

@pytest.mark.parametrize("model", ["HW", "BS", "V"])
def test_zero_volatility_skips_statistical_tests(validate, model):
    validation = validate(model, sigma=0.0)
    assert names_with_status(validation, "FAIL") == []
    assert "Enough scenarios" in names_with_status(validation, "INFO")

@pytest.mark.parametrize("epsilon", [0.0, np.nan])
def test_black_scholes_does_not_need_epsilon(validate, epsilon):
    # The input check ignores epsilon for Black-Scholes, so the validation must not use it
    validation = validate("BS", tolerance=epsilon)
    assert names_with_status(validation, "FAIL") == []
    assert "Step size epsilon" not in [result.name for result in validation["results"]]

# Wrong scenarios fail

def shift_rate(paths):
    # Short rate 1 bp too high, with a consistent discount factor
    factor = np.exp(-0.0001 * paths["time"])
    return {**paths, "R": paths["R"] + 0.0001, "M": paths["M"] * factor, "I": paths["I"] / factor}

def scale_rate_noise(paths):
    # Volatility of the short rate 5% too high
    mean = np.mean(paths["R"], axis=0)
    return {**paths, "R": mean + 1.05 * (paths["R"] - mean)}

def shift_equity(paths):
    # Drift of the index 1 bp per year too high
    S = paths["S"] * np.exp(0.0001 * paths["time"])
    return {**paths, "S": S, "I": S}

def scale_equity_noise(paths):
    # Volatility 5% too high, with the correct convexity adjustment, so that the index is still a martingale
    time, sigma = paths["time"], 0.2
    log_martingale = np.log(paths["S"] * paths["M"])
    S = np.exp(1.05 * (log_martingale + sigma**2 * time / 2) - (1.05 * sigma)**2 * time / 2) / paths["M"]
    return {**paths, "S": S, "I": S}

def repeat_scenario(paths):
    return {name: values if name == "time" else np.vstack([values[:-1], values[:1]]) for name, values in paths.items()}

@pytest.mark.parametrize("model, change, expected", [
    ("HW", shift_rate, {"Mean of the short rate", "Mean of the logarithm"}),
    ("V", shift_rate, {"Mean of the short rate", "Mean of the logarithm"}),
    ("HW", scale_rate_noise, {"Variance of the random numbers"}),
    ("V", scale_rate_noise, {"Variance of the random numbers"}),
    ("BS", shift_equity, {"Mean of the logarithm"}),
    ("BS", scale_equity_noise, {"Variance of the random numbers"}),
    ("HW", repeat_scenario, {"No repeated scenarios"}),
])
def test_wrong_scenarios_fail(validate, model, change, expected):
    assert expected <= set(names_with_status(validate(model, change), "FAIL"))

def test_missing_convexity_adjustment_fails_martingale_test(validate):
    # Without the term -V(t)/2, the average discount factor is too high
    def remove_convexity(paths):
        log_index = np.log(paths["S"]) + 0.2**2 / 2 * paths["time"]
        return {**paths, "S": np.exp(log_index), "I": np.exp(log_index)}
    failed = names_with_status(validate("BS", remove_convexity), "FAIL")
    assert {"Martingale test", "Martingale test from a future date", "Put options"} <= set(failed)

def test_table_that_differs_from_the_simulation_fails(validate, monkeypatch):
    original_prepare = validation_tests.prepare_run
    def prepare_run(*arguments):
        run = original_prepare(*arguments)
        run.table = run.table.copy()
        run.table.iloc[1, 1] = np.nan
        return run
    monkeypatch.setattr(validation_tests, "prepare_run", prepare_run)
    assert names_with_status(validate("HW"), "FAIL") == ["Valid values", "Reproduced from the seed"]

def test_few_scenarios_give_a_warning(validate):
    assert names_with_status(validate("BS", num_paths=100), "WARNING") == ["Enough scenarios"]

def test_runs_with_the_same_seed_are_not_independent(validate):
    noise = {"first": validate("HW", seed=5)["noise"], "second": validate("BS", seed=5)["noise"], "third": validate("V", seed=6)["noise"]}
    result = validation_tests.check_independent_runs(noise)
    assert result.status == "FAIL"
    assert result.table.loc["first", "second"] == pytest.approx(1)
    del noise["second"]
    assert validation_tests.check_independent_runs(noise).status == "PASS"

# The text of the report

ALL_TESTS = [test for tests in validation_tests.CHAPTERS.values() for test in tests]

@pytest.mark.parametrize("test", ALL_TESTS, ids=lambda test: test.__name__)
def test_every_test_is_a_section_with_readable_formulas(test):
    validation_report = pytest.importorskip("validation_report")
    section = validation_tests.read_section(test)
    assert all(section.values())
    page = validation_report.write_text(section["background"]) + validation_report.write_text(section["test"])
    # Everything between dollar signs is drawn, and no LaTeX is left in the text
    text = re.sub(r"<svg.*?</svg>", "", page)
    assert "$" not in text and "\\" not in text

def test_section_names_are_unique_and_all_tests_have_a_chapter():
    names = [validation_tests.read_section(test)["name"] for test in ALL_TESTS]
    assert len(set(names)) == len(names)
    functions = {name for name in vars(validation_tests) if name.startswith("check_")}
    assert functions == {test.__name__ for test in ALL_TESTS}
    assert set(pytest.importorskip("validation_report").CHARTS) <= set(names)

# Investment strategies

@pytest.mark.parametrize("model", ["HW", "V"])
def test_bond_strategies_are_validated(validate, model):
    validation = validate(model)
    names = [result.name for result in validation["results"]]
    assert {"Buy-and-hold strategy", "Forward return strategy", "Reinvested bonds without volatility"} <= set(names)
    # Discount factor, five buy-and-hold strategies and four forward returns
    assert sum(len(result.criteria) for result in validation["results"]) == 10

@pytest.mark.parametrize("model", ["HW", "V"])
def test_bond_strategies_find_rates_that_do_not_match_the_discount_factor(validate, model):
    # The short rate is 50 bps too high, but the discount factor is correct. The bonds are then too cheap
    failed = names_with_status(validate(model, lambda paths: {**paths, "R": paths["R"] + 0.005}), "FAIL")
    assert {"Buy-and-hold strategy", "Forward return strategy"} <= set(failed)

def test_rolled_bonds_multiply_the_growth_of_each_bond():
    # Bonds with a maturity of 2 time steps. The strategies start at step 0 and at step 1
    log_growth = np.log([[1.1, 1.2, 1.3, 1.4, 1.5]])
    expected = [[1.1, 1.2, 1.1 * 1.3, 1.2 * 1.4, 1.1 * 1.3 * 1.5]]
    np.testing.assert_allclose(np.exp(validation_tools.roll_bonds(log_growth, 2)), expected)

def test_success_criteria_use_the_mean_and_the_largest_difference():
    assert validation_tests.summarise_difference("", np.array([0.001, -0.003]), 50, 100) == ["", pytest.approx(20), 50, pytest.approx(30), 100, "yes"]
    assert validation_tests.summarise_difference("", np.array([0.0, 0.0, 0.011]), 50, 100)[-1] == "no"

# Building blocks

def test_missing_value_cannot_pass():
    assert validation_tools.compare([0.0, np.nan], 1, "").status == "FAIL"

def test_put_price_matches_black_scholes():
    # Hull, Options, Futures and Other Derivatives: S = 42, K = 40, r = 10%, sigma = 20%, T = 0.5, put = 0.81
    mean = np.log(42) + (0.1 - 0.2**2 / 2) * 0.5
    price, _ = closed_formulas.calculate_put_price(-0.05, 0.0, mean, 0.2**2 * 0.5, 0.0, np.log(40))
    assert price == pytest.approx(0.8086, abs=1e-4)

def test_put_price_with_stochastic_discount_factor():
    # Compared with a direct simulation of the discount factor and the asset price
    mean_x, var_x, mean_y, var_y, cov_xy = -0.3, 0.04, -0.2, 0.09, 0.03
    x, y = np.random.default_rng(0).multivariate_normal([mean_x, mean_y], [[var_x, cov_xy], [cov_xy, var_y]], 500000).T
    payoff = np.exp(x) * np.maximum(0.9 - np.exp(y), 0)
    price, deviation = closed_formulas.calculate_put_price(mean_x, var_x, mean_y, var_y, cov_xy, np.log(0.9))
    assert abs(np.mean(payoff) - price) < 4.5 * deviation / np.sqrt(500000)
    assert np.std(payoff) == pytest.approx(deviation, rel=0.01)

def test_kolmogorov_smirnov_statistic():
    # The quantiles of the normal distribution have the smallest possible distance, 0.5/n
    n = 1000
    quantiles = closed_formulas.normal_quantile((np.arange(n) + 0.5) / n)
    assert validation_tools.calculate_ks_statistic(quantiles) == pytest.approx(0.5 / np.sqrt(n), abs=1e-4)
    assert validation_tools.calculate_ks_statistic(quantiles + 0.2) > validation_tools.KS_MAX

# The option of the main script

@pytest.fixture
def small_run(data_folder, tmp_path, monkeypatch):
    def write_parameters(num_paths, seeds):
        parameters = pd.read_csv(data_folder / "Parameters.csv", index_col=0)
        parameters["NoOfPaths"], parameters["NoOfSteps"], parameters["seed"] = num_paths, 12, seeds
        parameters.to_csv(data_folder / "Parameters.csv")
    monkeypatch.setattr(main, "REPOSITORY_ROOT", str(tmp_path))
    return write_parameters

def test_report_is_optional_and_does_not_change_the_scenarios(small_run, tmp_path):
    pytest.importorskip("matplotlib")
    small_run(1000, [1, 2, 3])
    main.main()
    scenarios = (tmp_path / "output" / "run.csv").read_bytes()
    report = tmp_path / "output" / "validation_report.html"
    assert not report.exists()

    main.main(validate=True)
    assert (tmp_path / "output" / "run.csv").read_bytes() == scenarios
    page = report.read_text(encoding="utf-8")
    assert all(name in page for name in ["HW-11", "BS-22", "V-33", "Martingale test", "All tests passed"])
    # Every test has a section, except the forward return: with 12 time steps, there is only one bond maturity
    assert page.count("<div class=\"label\">Background</div>") == len(ALL_TESTS) - 1

def test_report_without_curves_file(small_run, data_folder, tmp_path):
    # The comparison with the published curve is skipped, and all other tests still run
    pytest.importorskip("matplotlib")
    small_run(1000, [1, 2, 3])
    parameters = pd.read_csv(data_folder / "Parameters.csv", index_col=0)
    parameters.loc[[11, 22], "selected_curves_file"] = np.nan
    parameters.to_csv(data_folder / "Parameters.csv")
    main.main(validate=True)
    page = (tmp_path / "output" / "validation_report.html").read_text(encoding="utf-8")
    assert "All tests passed" in page and "0 warnings, 2 skipped" in page
    assert page.count("no selected_curves_file") == 2

def test_report_shows_the_seed_of_a_run_without_seed(small_run, tmp_path, monkeypatch):
    validation_report = pytest.importorskip("validation_report")
    small_run(200, [1, np.nan, 3])
    seeds = []
    original = validation_report.build_report
    def build_report(parameters, *arguments):
        seeds.extend(parameters["seed"])
        return original(parameters, *arguments)
    monkeypatch.setattr(validation_report, "build_report", build_report)
    main.main(validate=True)
    assert seeds[0] == 1 and seeds[2] == 3
    assert str(seeds[1]) in (tmp_path / "output" / "validation_report.html").read_text(encoding="utf-8")

def test_report_needs_enough_scenarios(small_run, monkeypatch):
    pytest.importorskip("matplotlib")
    small_run(50, [1, 2, 3])
    monkeypatch.setattr(main, "read_model_input", lambda run_id: pytest.fail("A run was started before the check"))
    with pytest.raises(ValueError, match="at least 100 scenarios"):
        main.main(validate=True)
