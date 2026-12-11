# Urban Air Pollution: Estimating PM2.5 Without Ground Sensors

Final project for the neuefische Data Science Bootcamp, based on the
[Zindi Urban Air Pollution Challenge](https://zindi.africa/competitions/zindiweekendz-learning-urban-air-pollution-challenge).

**Authors:** Seán Healy and Thanh Quynh Duong

## The problem

PM2.5 (particles smaller than 2.5 micrometres) is one of the most harmful air pollutants. Measuring it needs a
ground sensor in each city, and many cities, especially across Africa, have none. Satellites (Sentinel-5P) and
weather models (NOAA GFS) do cover every city, every day.

This project estimates **daily PM2.5 for a city from satellite and weather data alone**, so that a public-health
agency or NGO could:

- decide where a new physical sensor would add the most value
- flag likely high-pollution days for follow-up
- follow air-quality trends in places with no measurements

## Data

| | Train | Test |
|---|---|---|
| Cities | 340 | 179 (none overlap with train) |
| Rows (city-days) | 30,557 | 16,136 |
| Dates | 2 Jan – 4 Apr 2020 | 2 Jan – 4 Apr 2020 |
| Inputs | 77 satellite and weather columns | same |
| Target | daily PM2.5 (µg/m³) | to predict |

Train and test cover the same dates but **different cities**, so the task is estimating pollution in new
places, not forecasting. 62% of the variation in PM2.5 is between cities rather than between days.

The data is not included in this repository. Download `Train.csv` and `Test.csv` from the
[competition page](https://zindi.africa/competitions/zindiweekendz-learning-urban-air-pollution-challenge/data)
and place them in `data/`.

## Approach

**Framing:** supervised regression, one prediction per city per day.

**Metric:** RMSE in µg/m³, the competition metric. It penalises large misses heavily, which suits a health problem
where the most polluted days matter most.

**Validation:** 5-fold `GroupKFold` grouped by city. Every score comes from cities the model has never seen,
matching the real test set. All models and the baseline use the same folds.

**Data preparation**

- Removed `target_min`, `target_max`, `target_variance` and `target_count`: they summarise the sensor itself and
  would leak the target.
- Treated exact zeros in satellite readings as missing (for example, methane is about 1,850 ppb everywhere, so 0
  means "no reading"). Cloud fraction is the exception, since 0 can mean a clear sky.
- Filled missing tropospheric NO2 with total minus stratospheric NO2 (0.94 correlation where all three exist).
- Dropped daily satellite geometry (sensor and sun angles), keeping only each city's average sun angle as a rough
  location proxy.

**Feature engineering** (computed per city, never using PM2.5, so it works for any new city)

| Group | Idea |
|---|---|
| Raw readings | Today's weather and pollutant values |
| City profile | Each city's mean and standard deviation of every reading over the period |
| Deviation | Today's reading minus the city's mean |
| Smoothed | Centred 3-day and 7-day rolling means, which also fill cloudy gaps |
| Location proxy | City-average sun angles |
| Other | Cloud thickness, day of week, day of year |

This gives 246 features. A redundancy filter (Spearman correlation above 0.98) removes 28 near-duplicates, such
as cloud height vs. cloud pressure, leaving **218 features** with no loss of accuracy.

**Models:** a mean-prediction baseline, Ridge regression, Random Forest and LightGBM, each tuned with randomised
or grid search on the grouped folds.

## Results

Cross-validated RMSE on unseen cities:

| Model | RMSE (µg/m³) | vs. baseline |
|---|---|---|
| Baseline: always predict the mean | 47.11 | – |
| Ridge, raw readings only | 39.42 | 16% |
| Ridge, engineered features, tuned | 33.58 | 29% |
| LightGBM, raw readings only | 33.04 | 30% |
| Random Forest, tuned | 29.88 | 37% |
| LightGBM, tuned, log target | 29.50 | 37% |
| **LightGBM, tuned** | **28.44** | **40%** |

![Model comparison](figures/model_comparison.png)

**Key findings**

- Tuned LightGBM is the best model, about 40% better than the baseline.
- Feature engineering mattered as much as the choice of algorithm: the same LightGBM on raw readings only scores 33.04.
- Training on log(PM2.5) made RMSE worse, so the raw target is used.
- The strongest inputs are a city's average formaldehyde and carbon monoxide, then smoothed daily CO and NO2.
  All are produced by burning (traffic, industry, cooking fires, biomass burning).

![Feature importance](figures/feature_importance.png)

**Error analysis**

- The model pulls estimates towards the middle: it over-predicts clean days (+16 µg/m³ below 25) and
  under-predicts the most polluted days (−31 at 100–200, −101 above 200).
- Days above 100 µg/m³ are 16% of days but 58% of the squared error.
- It ranks cities well: predicted and actual city averages correlate at 0.87.
- When it predicts a high day, it is usually right. Used as an alert at 100 µg/m³, 76% of alerts were real high
  days and 60% of high days were caught.

![Error by pollution level](figures/error_by_band.png)

**Recommendation:** suitable for ranking places and prioritising where and when to look (for example sensor
placement), but not yet as the only basis for official health alerts on extreme days.

## Future work

- Real location data (coordinates, population density, land use, distance to roads and industry); city IDs are
  anonymised in this competition.
- Methods aimed at extreme values, such as quantile or Tweedie objectives, or a separate high-pollution-day classifier.
- Calibration with a short local sensor record in a target city.
- Past-only rolling windows so the model can run daily in real time.
- A full year of data to capture seasonality.

## Repository structure

```
ds-ml-project/
├── data/                         # Train.csv and Test.csv (download from Zindi, not tracked)
├── figures/                      # Plots saved by the notebook
├── models/
│   └── lightgbm_pm25.joblib      # Final trained LightGBM model
├── urban-air-pollution.ipynb     # Full analysis: EDA, features, models, error analysis
├── submission.csv                # Predictions for the Zindi test set
├── pyproject.toml / uv.lock      # Dependencies
└── .python-version
```

## How to run

This project uses [uv](https://docs.astral.sh/uv/) for the environment.

```bash
git clone <repository-url>
cd ds-ml-project
uv sync                 # creates .venv and installs the locked dependencies
```

1. Put `Train.csv` and `Test.csv` in `data/`.
2. Open `urban-air-pollution.ipynb` in VS Code or Jupyter and select the `.venv` kernel.
3. Run all cells. The notebook saves figures to `figures/`, the model to `models/lightgbm_pm25.joblib` and
   predictions to `submission.csv`.

A full run takes roughly 10–20 minutes on a laptop, mostly for the model tuning.

To load the trained model elsewhere:

```python
import joblib
model = joblib.load("models/lightgbm_pm25.joblib")
```

The model expects the 218 features built by `build_features` in the notebook, after the redundancy filter.

## References

- [Zindi: Urban Air Pollution Challenge](https://zindi.africa/competitions/zindiweekendz-learning-urban-air-pollution-challenge)
- [Sentinel-5P datasets in Google Earth Engine](https://developers.google.com/earth-engine/datasets/catalog/sentinel-5p)
- [NOAA GFS weather data](https://developers.google.com/earth-engine/datasets/catalog/NOAA_GFS0P25)
- [WHO global air quality guidelines (2021)](https://www.who.int/publications/i/item/9789240034228)
- [LightGBM documentation](https://lightgbm.readthedocs.io/)
- [scikit-learn: GroupKFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupKFold.html)

## License

See [LICENSE](LICENSE).