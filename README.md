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

LEG is a prototype. The term structure and all three models have unit tests, and all three models have a validation notebook.

## Getting started

1. Download the repository and go to its root folder:

```
git clone https://github.com/open-source-modelling/Light_Economic_Generator.git
cd Light_Economic_Generator
```

Without git, use Code > Download ZIP on the GitHub page.

2. Install the Python packages. The generator only needs `numpy` and `pandas`. The other packages in `requirements.txt` are for the tests and the validation notebooks. LEG is tested with Python 3.11 to 3.14.

```
pip install -r requirements.txt
```

3. For a quick first run, set `NoOfPaths` to 100 in every row of `data/Parameters.csv`. The output file is then about 3 MB, instead of about 340 MB with the 10000 scenarios of the example input.

4. Run the generator:

```
python src/main.py
```

The scenarios are written to `output/run.csv`, which replaces the file of the previous run. The columns of `Parameters.csv` are described in [Input](#input), and the output file in [Output](#output).

## Models

LEG supports 3 models. All of them use the EIOPA risk-free term structure, calculated with the Smith-Wilson algorithm, as input.

| Code | Model | What it simulates |
|--|--|--|
| `HW` | [Hull-White](https://github.com/open-source-modelling/insurance_python/tree/main/hull_white_one_factor) | Short rate $dr = (\theta(t) - a r) dt + \sigma dW$. The parameter $\theta(t)$ is fitted to the term structure, so the average simulated discount factor reproduces the input curve. |
| `V` | [Vasicek](https://github.com/open-source-modelling/insurance_python/tree/main/vasicek_one_factor) | Short rate $dr = \gamma (\mu - r) dt + \sigma dW$. Only the starting rate $r(0)$ is taken from the term structure, so the scenarios do not reproduce the input curve. With the example parameters, the Vasicek bond prices are up to 100 bps of yield away from the input curve. |
| `BS` | [Black-Scholes](https://github.com/open-source-modelling/insurance_python/tree/main/black_sholes) | Equity index $dS = r(t) S dt + \sigma S dW$ with $S(0) = 1$. The drift $r(t)$ is the deterministic short rate implied by the term structure, so the discounted index is a martingale. |

## Output types

The stochastic scenarios are available in two modalities, as an index (I) or as a discount factor (D):

| Model | Index (I) | Discount factor (D) |
|--|--|--|
| Hull-White, Vasicek | Bank account $\exp\left(\int_0^t r(s) ds\right)$ | $\exp\left(-\int_0^t r(s) ds\right)$, different for every scenario |
| Black-Scholes | Equity index $S(t)$ | Zero-coupon price $P(0,t)$ from the term structure, the same for every scenario |

## Input

Each row of `data/Parameters.csv` specifies one run. The input files it refers to (`selected_param_file` and `selected_curves_file`) are also stored in the folder `data`, and are given by their file name only. The example input:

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
| `a` | Mean reversion speed. | HW |
| `sigma` | Volatility per year, as a decimal number. For HW and V, the volatility of the short rate, between 0 and 0.1 (Ex. 0.01 for 1%). For BS, the volatility of the equity index, between 0 and 1 (Ex. 0.2 for 20%). | All |
| `epsilon` | Step size for the finite difference approximation of the instantaneous forward rate. Must be between 0.000001 and 0.1. For HW, it only affects the short rate, which is not part of the output. | HW, V |
| `Country` | EIOPA curve to use. Must match a column name in the curve files. See the [appendix](#appendix-countries-and-other-eiopa-data) for the available countries. | All |
| `selected_param_file` | Smith-Wilson calibration published by EIOPA (observed maturities, calibration vector, UFR, alpha). | All |
| `selected_curves_file` | Spot rates published by EIOPA. | All |
| `mu` | Long-term mean of the short rate. | V |
| `gamma` | Mean reversion speed. | V |
| `seed` | Seed of the random number generator. The same seed gives the same scenarios in every run. If blank, the scenarios are different in every run. Give each row its own seed: rows with the same seed and the same number of paths and steps use the same random numbers. | All |

`Parameters.csv` must have commas between the columns and a point as the decimal separator. A file with semicolons, as Excel saves it under many European regional settings, gives an error. Empty rows are ignored.

Before the first simulation starts, the generator checks every row of `Parameters.csv` and stops with a single error that lists all the problems found, for example an unknown model or output type, a parameter outside its valid range, a missing input file or a country that is not in the input files. Only the parameters used by the model of a row are checked (column "Used by"). All rows must have the same `T` and `NoOfSteps`, because they are written into one table. Rows with the same seed give a warning.

## Output

The generator writes all scenarios into `output/run.csv` in the root folder of the repository, with the runs appended one below the other. Each row is one scenario, indexed by `Run` (model code and calibration id, Ex. `HW-11`), `Type` (`I` for index or `D` for discount factor, see [Output types](#output-types)) and `Scenario_number`. The columns are the time points in years, from 0 to T in steps of T/NoOfSteps. If every row has a seed, running the generator again with the same input gives the same file.

The example input generates 10000 scenarios for each of the 3 rows. The resulting file is about 340 MB.

## Folder structure

```
Light_Economic_Generator/
├── src/                              Model code and the script that runs the generator
│   ├── main.py                           Runs all rows of Parameters.csv and writes the output
│   ├── read_input.py                     Reads Parameters.csv and the EIOPA input files
│   ├── term_structure.py                 Smith-Wilson term structure and forward rates
│   ├── black_scholes.py                  Black-Scholes equity index
│   ├── integral_variance.py              Variance of the integrated short rate (Hull-White and Vasicek)
│   ├── hull_white.py                     Hull-White short rate
│   ├── vasicek.py                        Vasicek short rate
│   └── scenario_table.py                 Output table of one run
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
│   ├── test_main.py
│   └── conftest.py                       Shared test fixtures (a copy of the folder data, a non-flat curve)
├── data/                             Input files
│   ├── Parameters.csv                    Run specifications
│   ├── Param_no_VA.csv                   Smith-Wilson calibration published by EIOPA
│   └── Curves_no_VA.csv                  Spot rates published by EIOPA
├── output/                           Generated scenarios (created by the generator, not in git)
├── images/                           Logo used in this README
├── requirements.txt                  Python packages used by the generator, the tests and the notebooks
├── .github/workflows/tests.yml       Runs the unit tests on GitHub Actions
└── pytest.ini                        Test configuration (tests in unit_tests, code in src)
```

## Main script

The script that starts the prototype is `src/main.py`. It reads the input files from the folder `data` and writes the output to the folder `output`. Both paths are relative to the root folder of the repository, so the script can also be started from any other folder.

```python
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
 - `test_main.py` runs the whole generator with a small number of scenarios and checks that the output file contains all runs. It also checks that an output file that cannot be written gives an error before the first simulation.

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

The example files contain these curves: Euro, Austria, Belgium, Bulgaria, Croatia, Cyprus, Czech Republic, Denmark, Estonia, Finland, France, Germany, Greece, Hungary, Iceland, Ireland, Italy, Latvia, Liechtenstein, Lithuania, Luxembourg, Malta, Netherlands, Norway, Poland, Portugal, Romania, Russia, Slovakia, Slovenia, Spain, Sweden, Switzerland, United Kingdom, Australia, Brazil, Canada, Chile, China, Colombia, Hong Kong, India, Japan, Malaysia, Mexico, New Zealand, Singapore, South Africa, South Korea, Taiwan, Thailand, Turkey, United States.

To use another date, download the monthly release from the [EIOPA website](https://www.eiopa.europa.eu/tools-and-data/risk-free-interest-rate-term-structures_en). Two of its Excel files are needed, `..._Term_Structures.xlsx` and `..._Qb_SW.xlsx`. Prepare two csv files in the folder `data`. They only need the countries that you use, for example Slovenia:

1. The curves file has the maturities 1 to 150 and the spot rates from the sheet `RFR_spot_no_VA`:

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

3. Enter the two file names and the country in `Parameters.csv`.

For curves with the volatility adjustment, use the sheets `RFR_spot_with_VA` and `SW_Qb_with_VA`. In Excel, set the number format to General before saving as csv, because Excel saves the numbers as they are displayed.
