# Predicting customer yearly spending

How closely can four engagement measurements predict annual spending for an unseen customer? This notebook fits ordinary least squares to synthetic customer data, compares it with a training-mean baseline and evaluates Ridge regression by five-fold cross-validation within each training partition.

## Open in Jupyter on this Mac

```bash
cd "/Users/Zhuanz/Desktop/Linear Regression"
conda activate ecommerce-spending
jupyter notebook notebooks/customer_spending.ipynb
```

Select **Ecommerce Spending (Conda)** and choose **Restart Kernel and Run All Cells**. The notebook regenerates the run artifacts. Open [the executed copy](reports/customer_spending.executed.ipynb) to read the results directly.

## Set up another machine

Run the following in the project root.

```bash
conda create -n ecommerce-spending python=3.11 pip -y
conda activate ecommerce-spending
python -m pip install -r requirements.txt
python -m spending.data --fetch
python -m ipykernel install --user --name ecommerce-spending
```

For a venv installation, replace the first two commands with `python3.11 -m venv .venv` and `source .venv/bin/activate`.

## Run and verify

```bash
mkdir -p reports
jupyter nbconvert --to notebook --execute notebooks/customer_spending.ipynb \
  --ExecutePreprocessor.kernel_name=ecommerce-spending --ExecutePreprocessor.timeout=300 \
  --output customer_spending.executed.ipynb --output-dir=reports
python -m pytest -q
python -m spending.predict --run report-reproduction --input examples/customer.json
python -m streamlit run app.py
```

The app can run directly from the shipped checkpoints and aggregate plots. To rebuild one missing checkpoint, run either command after fetching the CSV.

```bash
python -m spending.train --run report-reproduction
python -m spending.train --run written-protocol
```

![Running Customer Spending Explorer](reports/explorer.png)

## Data and experiment design

The [public dataset mirror](https://github.com/raulperezalejo/Data-Analytics-Ecommerce-Linear-Regression) supplies 500 synthetic customer records. [Input and checksum instructions](data/README.md) describe local-file recovery. Only numeric measurements enter the notebook and model. The observed minimum average session is 29.53 minutes versus 25.91 in the report.

The screenshot coefficients correspond to a shuffled 70/30 split with seed 101. The written protocol specifies 80/20 and omits the seed, so the reconstruction uses 42. The two runs evaluate different groups of customers. Each scaler uses its own training rows. Within each run, OLS and the baseline predict exactly the same held-out customers.

## Measured results

| Run | Train / test | MAE ($) | MSE ($²) | RMSE ($) | R² | Baseline RMSE ($) |
|---|---:|---:|---:|---:|---:|---:|
| report-reproduction | 350 / 150 | 7.2281 | 79.8131 | 8.9338 | 0.989005 | 85.2213 |
| written-protocol | 400 / 100 | 8.5584 | 109.8637 | 10.4816 | 0.977813 | 71.6313 |

Ridge with alpha 1 lowered training cross-validation RMSE from $10.4810 to $10.4779 on the first split and from $9.8770 to $9.8752 on the second. Both improvements were under one cent. The app uses the specified OLS model. The reference run estimates $494.06 for the example profile. One additional membership year raises that estimate by $61.28 with the other inputs fixed. This association in synthetic data cannot establish the return from a marketing intervention.

Each run folder contains its checkpoint, checksum, split indices, versions, coefficients, numeric diagnostics and plots. The [comparison table](reports/comparison.csv) includes both models and both mean baselines.
