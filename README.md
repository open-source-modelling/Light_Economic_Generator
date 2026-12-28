<div align="center">
  <a href="https://github.com/open-source-modelling" target="_blank">
    <picture>
      <img src="images/OSM_logo.jpeg" width=280 alt="Logo"/>
    </picture>
  </a>
</div>


<h1 align="center" style="border-bottom: none">
  <b>
    🐍 Light Economic Generator 🐍     
  </b>
</h1>

<div align="center">
  <a href="https://github.com/open-source-modelling/Light_Economic_Generator/actions/workflows/tests.yml">
    <img src="https://github.com/open-source-modelling/Light_Economic_Generator/actions/workflows/tests.yml/badge.svg?branch=main" alt="Tests"/>
  </a>
</div>

</br>

The purpose of this repository is to create an open-source stochastic economic scenario generator using algorithms previously published by Open-Source Modelling (OSM).

The term structure and all three models have unit tests, and all three models have a validation notebook.

## Run it in the browser

The [web page of the generator](https://open-source-modelling.github.io/Light_Economic_Generator/) runs all three models without any installation. Choose a model, a country and the parameters, look at the charts, and download the scenarios (`run.csv`) and the inputs (`Parameters.csv`).

The page runs the code in `src` inside the browser, with [Pyodide](https://pyodide.org), so the inputs stay on your computer. For the same `Parameters.csv`, its scenarios agree with those of the Python version to about 13 digits. A run can have up to 100000 scenarios with 600 time steps. This needs about 4 GB of memory, so use fewer scenarios on a small computer or a phone.

To open the page from your own copy of the repository, run this command in the root folder and go to http://localhost:8000/web/:

```
python -m http.server --bind 127.0.0.1 8000
```

## Getting started

1. Download the repository and go to its root folder:

```
git clone https://github.com/open-source-modelling/Light_Economic_Generator.git
cd Light_Economic_Generator
```

Without git, use Code > Download ZIP on the GitHub page.

2. Install the Python packages. The generator only needs `numpy` and `pandas`. The other packages in `requirements.txt` are for the validation and calibration reports (`matplotlib`), the [import of EIOPA releases](#using-another-date) (`openpyxl`), the tests and the validation notebooks. LEG is tested with Python 3.11 to 3.14.

```
pip install -r requirements.txt
```

3. For a quick first run, set `NoOfPaths` to 100 in every row of `data/Parameters.csv`. The output file is then about 3 MB, instead of about 340 MB with the 10000 scenarios of the example input.

4. Run the generator:

```
python src/main.py
```

The scenarios are written to `output/run.csv`, which replaces the file of the previous run. The columns of `Parameters.csv` are described in [Input](#input), and the output file in [Output](#output).

5. To also check the scenarios, add the option `--validate`. It writes a report to `output/validation_report.html`, see [Validation report](#validation-report):

```
python src/main.py --validate
```

## Models

LEG supports 3 models. All of them use the EIOPA risk-free term structure, calculated with the Smith-Wilson algorithm, as input.

| Code | Model | What it simulates |
|--|--|--|
| `HW` | [Hull-White](https://github.com/open-source-modelling/insurance_python/tree/main/hull_white_one_factor) | Short rate $dr = (\theta(t) - a r) dt + \sigma dW$. The parameter $\theta(t)$ is fitted to the term structure, so the average simulated discount factor reproduces the input curve. |
| `V` | [Vasicek](https://github.com/open-source-modelling/insurance_python/tree/main/vasicek_one_factor) | Short rate $dr = \gamma (\mu - r) dt + \sigma dW$. Only the starting rate $r(0)$ is taken from the term structure, so the scenarios do not reproduce the input curve. With the example parameters, the Vasicek bond prices are up to 132 bps of yield away from the input curve. |
| `BS` | [Black-Scholes](https://github.com/open-source-modelling/insurance_python/tree/main/black_sholes) | Equity index $dS = r(t) S dt + \sigma S dW$ with $S(0) = 1$. The drift $r(t)$ is the deterministic short rate implied by the term structure, so the discounted index is a martingale. |

## Output types

The stochastic scenarios are available in two modalities, as an index (I) or as a discount factor (D):

| Model | Index (I) | Discount factor (D) |
|--|--|--|
| Hull-White, Vasicek | Bank account $\exp\left(\int_0^t r(s) ds\right)$ | $\exp\left(-\int_0^t r(s) ds\right)$, different for every scenario |
| Black-Scholes | Equity index $S(t)$ | Zero-coupon price $P(0,t)$ from the term structure, the same for every scenario |

## Input

Each row of `data/Parameters.csv` specifies one run. The input files it refers to (`selected_param_file` and `selected_curves_file`) are also stored in the folder `data`, and are given by their file name only. To build these files from a monthly EIOPA release, see [Using another date](#using-another-date). The example input:

| Calibration_ID | model | Type | NoOfPaths | NoOfSteps | T | a | sigma | epsilon | Country | selected_param_file | selected_curves_file | mu | gamma | seed |
|--|--|--|--|--|--|--|--|--|--|--|--|--|--|--|
| 11 | HW | I | 10000 | 600 | 50 | 0.05 | 0.008 | 0.01 | Slovenia | Param_no_VA.csv | Curves_no_VA.csv | 0 | 0 | 1 |
| 22 | BS | I | 10000 | 600 | 50 | 0 | 0.2 | 0.01 | Slovenia | Param_no_VA.csv | Curves_no_VA.csv | 0 | 0 | 2 |
| 33 | V | D | 10000 | 600 | 50 | 0 | 0.02 | 0.01 | Slovenia | Param_no_VA.csv | Curves_no_VA.csv | 0.02 | 0.3 | 3 |

| Column | Description | Used by |
|--|--|--|
| `Calibration_ID` | Unique identifier of the run. | All |
| `model` | Model code: `HW`, `V` or `BS`. | All |
| `Type` | Output type: `I` (index) or `D` (discount factor). | All |
| `NoOfPaths` | Number of stochastic scenarios. | All |
| `NoOfSteps` | Number of time steps (Ex. 600 monthly steps for 50 years). | All |
| `T` | Time horizon in years. | All |
| `a` | Mean reversion speed. See [Hull-White calibration](#hull-white-calibration) for an estimate from past curves. | HW |
| `sigma` | Volatility per year, as a decimal number. For HW and V, the volatility of the short rate, between 0 and 0.1 (Ex. 0.01 for 1%). For BS, the volatility of the equity index, between 0 and 1 (Ex. 0.2 for 20%). | All |
| `epsilon` | Step size for the finite difference approximation of the instantaneous forward rate. Must be between 0.000001 and 0.1. For HW, it only affects the short rate, which is not part of the output. | HW, V |
| `Country` | EIOPA curve to use. Must match a column name in the curve files. See the [appendix](#appendix-countries-and-other-eiopa-data) for the available countries. | All |
| `selected_param_file` | Smith-Wilson calibration published by EIOPA (observed maturities, calibration vector, UFR, alpha). | All |
| `selected_curves_file` | Optional. Spot rates published by EIOPA, to check the parameter file. See the explanation below. | Validation |
| `mu` | Long-term mean of the short rate. | V |
| `gamma` | Mean reversion speed. | V |
| `seed` | Seed of the random number generator. The same seed gives the same scenarios in every run. If blank, the scenarios are different in every run. Give each row its own seed: rows with the same seed and the same number of paths and steps use the same random numbers. | All |

The generator calculates the curve from `selected_param_file` alone, so the scenarios are the same with and without `selected_curves_file`. The spot rates are only used to check that this curve is equal to the published one. You can therefore leave the column blank:

 - With the option `--validate`, the test "Published EIOPA curve" is then skipped. The report shows this, and all other tests still run.
 - Without this test, an error in a parameter file that was prepared by hand can stay unnoticed. The command `src/import_eiopa.py` does the same check when it builds the files.
 - The validation notebooks always need the file.

`Parameters.csv` must have commas between the columns and a point as the decimal separator. A file with semicolons, as Excel saves it under many European regional settings, gives an error. Empty rows are ignored.

Before the first simulation starts, the generator checks every row of `Parameters.csv` and stops with a single error that lists all the problems found, for example an unknown model or output type, a parameter outside its valid range, a missing input file or a country that is not in the input files. A blank `selected_curves_file` is allowed, but a file name that is entered is checked. Only the parameters used by the model of a row are checked (column "Used by"). All rows must have the same `T` and `NoOfSteps`, because they are written into one table. Rows with the same seed give a warning.

## Output

The generator writes all scenarios into `output/run.csv` in the root folder of the repository, with the runs appended one below the other. Each row is one scenario, indexed by `Run` (model code and calibration id, Ex. `HW-11`), `Type` (`I` for index or `D` for discount factor, see [Output types](#output-types)) and `Scenario_number`. The columns are the time points in years, from 0 to T in steps of T/NoOfSteps. If every row has a seed, running the generator again with the same input gives the same file.

The example input generates 10000 scenarios for each of the 3 rows. The resulting file is about 340 MB.

## Validation report

With the option `--validate`, the generator validates the scenarios after writing them, and saves the results in `output/validation_report.html`. The report is a single file that opens in any browser and can be printed to PDF. The scenarios are the same with and without the option. For the example input, the whole run takes about a minute.

The report reads like a textbook. It starts with the overall result and an overview of all tests, and then explains the symbols once. After that, every test has its own short section with three parts:

1. **Background**: the idea and the formula behind the test.
2. **Test**: what is calculated, what it is compared with, and the limit.
3. **Result**: the largest deviation of every run, with a chart where it helps.

| Chapter | What is tested |
|--|--|
| Term structure | Published EIOPA spot rates (skipped without `selected_curves_file`), $P(0,0) = 1$, convergence to the ultimate forward rate, the step size `epsilon` (HW, V), and the curve that follows from the Vasicek parameters, which differs from the input curve by design. |
| Without volatility | With $\sigma = 0$, the scenarios and the short rate are equal to the closed form, and bonds that are reinvested at maturity earn the risk-free rate. |
| Random numbers | Mean, variance, skewness, kurtosis, normal distribution, and independence over time, between scenarios and between runs. |
| Distribution | Mean, variance, normal distribution and percentiles of the short rate, the discount factor and the index, the mean reversion, and the covariance of the short rate and the discount factor. |
| Martingale | The average discount factor or discounted index has its expected value at every time step, seen from today and from future dates. For Vasicek, the expected value is the closed-form Vasicek price. For Hull-White and Vasicek, two investment strategies are also tested for every start date: bonds of 1 to 5 years that are reinvested at maturity, and borrowing for $K$ years to invest for $K+1$ years. The last test checks that there are enough scenarios. |
| Prices | Future prices of zero-coupon bonds, and put options on a 10 year bond (HW, V) or on the equity index (BS), compared to closed formulas. |
| Output | Number of scenarios and time steps, time grid, missing or negative values, starting value 1, repeated scenarios, a second simulation with the same seed, and `run.csv` read again. |

In the code, every test is one function in `src/validation_tests.py`, in the same order as in the report. The docstring of the function has the same three-part structure, and the report prints its background and test. To add a test, write a function with such a docstring and add it to `CHAPTERS` at the end of the file.

The expected values are calculated separately from the simulation, for example with a numerical integral instead of the closed formula in `integral_variance.py`. Deviations with random noise are measured in standard errors, with a limit of 4.5, as in the notebooks. A correct run can still fail by chance, mainly with few scenarios. If a test fails, repeat the run with another seed and more scenarios: an error in the model fails again. A warning means that the noise is so large that the tests can miss errors.

The strategies come from the repository [Validation_Economic_Stochastic_Generator](https://github.com/open-source-modelling/Validation_Economic_Stochastic_Generator). For comparison, the report also shows whether each run meets the success criteria of that repository, which are fixed limits in bps. They do not change the result of the report, because the noise of a correct run can exceed a fixed limit.

The report needs at least 100 scenarios per run. If the seed of a row is blank, a random seed is chosen and shown in the report. The report does not check whether the parameters fit the market, and it lists what else is not validated.

## Hull-White calibration

The parameters `a` and `sigma` of the Hull-White model can be estimated from past EIOPA curves:

```
python src/calibrate.py
```

This takes a few seconds. It estimates the parameters for every `HW` row of `Parameters.csv`, prints them, and writes a report to `output/calibration_report.html`. `Parameters.csv` is not changed: to use the suggested values, enter them yourself.

In the model, the spot rate with maturity $\tau$ has the yearly volatility $\sigma (1 - e^{-a \tau}) / (a \tau)$. The calibration calculates the observed volatility from the monthly changes of the published spot rates, and chooses `a` and `sigma` so that the formula is as close as possible to it. It uses maturities from 5 years up to the last maturity with market data. By default, the history covers the 5 years up to the date of the curve of the run. The command finds this date by comparing the spot rates, calculated from `selected_param_file`, with the history.

| Option | Description |
|--|--|
| `--years 10` | Length of the history in years. |
| `--end 2022-12` | Last month of the history. By default, the month in which EIOPA published the curve of the run. |
| `--a 0.05` | Uses this mean reversion speed and only estimates `sigma`. |

The report compares the observed and the fitted volatility, shows how certain the estimate is and how it depends on the period, and shows the range of the short rate that follows from the parameters. Two limits are important:

 - The parameters are not market consistent. They describe how rates moved in the past, and not the prices of options today, such as swaptions.
 - The history often shows little mean reversion. For the example input, the estimate is `a` = 0.024 and `sigma` = 0.0104. With the whole history since 2015, it is `a` = 0.001. With such a small `a`, the range of the short rate becomes very wide after many years. If that is not plausible for your purpose, choose `a` yourself with the option `--a`.

The past curves are in `data/Curves_history_no_VA.csv`, with one row per month and country and the spot rates for 1 to 30 years. The file covers December 2014 to July 2026, and November 2026. The months August to October 2026 are missing, so the calibration of the example input uses 56 of the 60 monthly changes and gives a warning. To add a month, take the spot rates from the sheet `RFR_spot_no_VA` of the EIOPA release (see the [appendix](#appendix-countries-and-other-eiopa-data)) and add a row for your country.

## Folder structure

```
Light_Economic_Generator/
├── src/                              Model code and the script that runs the generator
│   ├── main.py                           Runs all rows of Parameters.csv and writes the output
│   ├── read_input.py                     Reads Parameters.csv and the EIOPA input files
│   ├── import_eiopa.py                   Script that builds the EIOPA input files from a monthly release
│   ├── term_structure.py                 Smith-Wilson term structure and forward rates
│   ├── black_scholes.py                  Black-Scholes equity index
│   ├── integral_variance.py              Variance of the integrated short rate (Hull-White and Vasicek)
│   ├── hull_white.py                     Hull-White short rate
│   ├── vasicek.py                        Vasicek short rate
│   ├── scenario_table.py                 Output table of one run
│   ├── validation_tests.py               Tests of the validation report, one function per test
│   ├── validation_tools.py               Limits, statistics and preparation of a run for the tests
│   ├── validation_report.py              Charts and HTML page of the validation report
│   ├── closed_formulas.py                Closed formulas used by the validation and the calibration
│   ├── report_tools.py                   Page style, tables and charts used by both reports
│   ├── calibrate.py                      Script that estimates the Hull-White parameters
│   ├── calibration.py                    Calculations of the Hull-White calibration
│   └── calibration_report.py             Charts and HTML page of the calibration report
├── notebooks/                        Validation notebooks
│   ├── validation_black_scholes.ipynb
│   ├── validation_hull_white.ipynb
│   └── validation_vasicek.ipynb
├── unit_tests/                       Unit tests
│   ├── test_term_structure.py
│   ├── test_hull_white.py
│   ├── test_vasicek.py
│   ├── test_black_scholes.py
│   ├── test_integral_variance.py
│   ├── test_small_mean_reversion.py
│   ├── test_seed.py
│   ├── test_input_validation.py
│   ├── test_import_eiopa.py
│   ├── test_main.py
│   ├── test_validation.py
│   ├── test_calibration.py
│   └── conftest.py                       Shared test fixtures (a copy of the folder data, a non-flat curve)
├── data/                             Input files
│   ├── Parameters.csv                    Run specifications
│   ├── Param_no_VA.csv                   Smith-Wilson calibration published by EIOPA
│   ├── Curves_no_VA.csv                  Spot rates published by EIOPA (optional)
│   └── Curves_history_no_VA.csv          Past EIOPA spot rates, used by the calibration
├── output/                           Generated scenarios and reports (created by the generator, not in git)
├── web/                              Web page that runs the generator in the browser
│   ├── index.html                        Form, charts and downloads
│   ├── worker.js                         Loads Python and the model code in the background
│   └── run_model.py                      Connects the page to the model code in src
├── index.html                        Sends visitors of the GitHub Pages site to the folder web
├── .nojekyll                         Makes GitHub Pages publish the files as they are
├── images/                           Logo used in this README
├── requirements.txt                  Python packages used by the generator, the tests and the notebooks
├── .github/workflows/tests.yml       Runs the unit tests on GitHub Actions
└── pytest.ini                        Test configuration (tests in unit_tests, code in src)
```

## Main script

The script that starts the prototype is `src/main.py`. It reads the input files from the folder `data` and writes the output to the folder `output`. Both paths are relative to the root folder of the repository, so the script can also be started from any other folder.

```python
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
```

## Tests and validation

The unit tests are in the folder `unit_tests`:

 - `test_term_structure.py` contains the unit tests for the term structure: the spot rates of every curve in the EIOPA files compared to the published spot rates (Test 1 of the validation notebooks), the prices for a list and a single maturity, and the instantaneous forward rate.
 - `test_hull_white.py` contains the unit tests for the Hull-White parameter $\theta(t)$ and the Hull-White simulation, including the mean of the short rate and input validation.
 - `test_vasicek.py` contains the unit tests for the Vasicek simulation: the output structure, the initial short rate, deterministic checks, the distribution of the short rate, closed-form prices of bonds and bond options, and input validation.
 - `test_black_scholes.py` contains the unit tests for the Black-Scholes simulation: input validation, the index without volatility, a martingale test of the discounted index, and the variance of the log index.
 - `test_integral_variance.py` contains the unit tests for the variance of the integrated short rate, used by the Hull-White and Vasicek models, compared to the exact value for small and large mean reversion.
 - `test_small_mean_reversion.py` contains the unit tests for the Hull-White and Vasicek discount factors with a mean reversion speed close to 0: their mean and the variance of their logarithm.
 - `test_seed.py` contains the unit tests for the seed of the random number generator, for all three models and for reading the seed from `Parameters.csv`.
 - `test_input_validation.py` contains the unit tests for reading `Parameters.csv` and its checks before the first simulation, and for the check of the output type.
 - `test_validation.py` contains the unit tests for the validation report: correct scenarios pass, scenarios with a deliberate error (for example a volatility 5% too high or a drift 1 bp too high) fail, and the report does not change the scenarios.
 - `test_calibration.py` contains the unit tests for the Hull-White calibration: known parameters are recovered from exact volatilities and from simulated scenarios, the history file contains the published curves, and unusual data gives a warning.
 - `test_import_eiopa.py` contains the unit tests for the import of an EIOPA release: a small release made from the example files gives back the same values, and a release with a wrong or missing value is not imported.
 - `test_main.py` runs the whole generator with a small number of scenarios and checks that the output file contains all runs, and that the scenarios are the same without `selected_curves_file`. It also checks that an output file that cannot be written gives an error before the first simulation.

Besides a flat curve, the tests use a non-flat curve with closed-form forward rates (Nelson-Siegel, defined in `conftest.py`). On a flat curve, the forward rate is equal to the spot rate and its derivative is 0, which would hide errors in both.

Run all tests from the root folder of the repository with:

```
pytest
```

The tests also run on GitHub Actions (`.github/workflows/tests.yml`) on every push to `main` and on every pull request, with Python 3.11, 3.12, 3.13 and 3.14. The badge at the top of this README shows the result of the latest run on `main`.

The validation notebooks are in the folder `notebooks`. They read the input files from the folder `data` and import the model code from the folder `src`. They can be started from the folder `notebooks` or from the root folder of the repository, for example with:

```
jupyter notebook notebooks/validation_hull_white.ipynb
```

The notebooks:

 - `validation_black_scholes.ipynb` validates the Black-Scholes model: the term structure against the EIOPA published curve, deterministic checks, a martingale test and the distribution of the log return.
 - `validation_hull_white.ipynb` validates the Hull-White model: the term structure against the EIOPA published curve, deterministic checks, a martingale test, the distribution of the short rate and closed-form prices of bonds and bond options.
 - `validation_vasicek.ipynb` validates the Vasicek model: the term structure against the EIOPA published curve, deterministic checks, closed-form bond prices, the distribution of the short rate and closed-form prices of future bonds and bond options. It also shows how far the Vasicek bond prices are from the input curve.

## Appendix: Countries and other EIOPA data

The example files contain these curves: Euro, Austria, Belgium, Bulgaria, Croatia, Cyprus, Czech Republic, Denmark, Estonia, Finland, France, Germany, Greece, Hungary, Iceland, Ireland, Italy, Latvia, Liechtenstein, Lithuania, Luxembourg, Malta, Netherlands, Norway, Poland, Portugal, Romania, Slovakia, Slovenia, Spain, Sweden, Switzerland, United Kingdom, Australia, Canada, China, Colombia, Hong Kong, Japan, Taiwan, United States.

### Using another date

EIOPA publishes new curves every month. The command `src/import_eiopa.py` builds the two input files from a release:

1. Download the monthly release from the [EIOPA website](https://www.eiopa.europa.eu/tools-and-data/risk-free-interest-rate-term-structures_en). It is a zip file, which does not have to be extracted.

2. Run the command with the path of the zip file, for example:

```
python src/import_eiopa.py EIOPA_RFR_20260630.zip
```

3. Enter the two file names that the command prints, and the country, in `Parameters.csv`:

```
Imported and checked 41 curves. To use them, enter these values in Parameters.csv:
  selected_param_file:  Param_20260630_no_VA.csv
  selected_curves_file: Curves_20260630_no_VA.csv
```

The files are written to the folder `data` and contain all countries of the release. If they already exist, they are replaced. `Parameters.csv` is not changed. For the curves with the volatility adjustment, add the option `--va`. The files then end with `with_VA`.

Before the files are written, the command calculates the spot rates of every country from the parameters, and compares them with the published spot rates. If the difference is 0.1 bps or more for any country, it stops with an error and writes no files.

EIOPA now uses the name Czechia. The command writes Czech Republic, as in the example files and in the history of the calibration.

### Layout of the input files

The two files can also be prepared by hand. They only need the countries that you use. The data is in two Excel files of the release, `..._Term_Structures.xlsx` and `..._Qb_SW.xlsx`. For Slovenia, the files look like this:

1. The curves file, which is [optional](#input), has the maturities 1 to 150 and the spot rates from the sheet `RFR_spot_no_VA`:

```
Country,Slovenia
1,0.02592
2,0.02607
...
```

2. The parameter file starts with the six rows `Coupon_freq` to `CRA` from the same sheet, in this order. Below them are the maturities and the calibration vector from the sheet `SW_Qb_no_VA`, where the country code (Ex. `SI`) is above the calibration vector and the maturities are one column to the left:

```
Country,Slovenia_Maturities,Slovenia_Values
Coupon_freq,,1
LLP,,20
Convergence,,40
UFR,,3.3
alpha,,0.073103
CRA,,10
1,1,2.0714969213274843
2,2,0.3994243090634788
...
```

For curves with the volatility adjustment, use the sheets `RFR_spot_with_VA` and `SW_Qb_with_VA`. In Excel, set the number format to General before saving as csv, because Excel saves the numbers as they are displayed.
