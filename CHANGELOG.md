# Changelog

## 0.1.0 - 2026-12-29

First release.

### Included
- Hull-White and Black-Scholes scenarios based on the EIOPA risk-free curve
- Vasicek scenarios that take their starting rate from the EIOPA risk-free curve
- Web page to run the models in the browser: https://osm-esg.com
- Validation report (`python src/main.py --validate`)
- Hull-White calibration from past EIOPA curves (`python src/calibrate.py`)
- Import of EIOPA monthly releases (`python src/import_eiopa.py`)
- EIOPA curves for the euro and 40 countries, end of November 2026, without volatility adjustment

### Known limits
- The example parameters are not calibrated to market prices
- Interest rates and equity are not simulated together: each run uses a single model, and Black-Scholes uses deterministic interest rates
- The calibration history has no curves for August to October 2026
