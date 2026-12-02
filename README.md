# CSCI 521 - Data Cleaning and Preparation Pipeline

## Overview
This project is a Python data cleaning and integration pipeline for retail operations data. It takes four raw CSV files (`customers`, `orders`, `products`, and `order_items`), cleans and standardizes them, repairs duplicate and referential integrity issues, adds anomaly flags and normalized columns, and outputs five cleaned CSV files including a combined `master.csv`.

## Requirements
- Python 3.8+
- `pandas`
- `numpy`

You can install the required packages with:
```bash
pip install -r requirements.txt
```

## Source Files (`src/`)
- `pipeline.py` - Main entry point that runs the full automated pipeline, validates the outputs, and prints a before/after quality summary
- `integration.py` - Handles duplicate mapping/removal, foreign key remapping, `-1` placeholder records for orphan keys, and building `master.csv`
- `missing_data.py` - Handles missing emails, mode imputation for missing order dates, inverted ship date flagging, and ISO `YYYY-MM-DD` date formatting
- `standardizer.py` - Standardizes US state codes, phone numbers (digits only), text casing/spacing, and product categories
- `normalizer.py` - Flags invalid quantities/prices, negative financials, IQR outliers, and computes Min Max normalized columns
- `profiler.py` - Phase 1 data profiling and quality assessment script

## How to Run
Run the pipeline from the project root directory:

```bash
python src/pipeline.py
```

By default, the script reads raw files from `data/` and writes the cleaned files to `output/`. You can also specify custom folders:

```bash
python src/pipeline.py --input-dir path/to/raw_data --output-dir path/to/output
```

The script automatically detects either standard filenames (`customers.csv`, `orders.csv`, `products.csv`, `order_items.csv`) or the `_large` filenames (`customers_large.csv`, etc.).

## Outputs
Running the pipeline generates five clean CSV files in the output directory:
1. `customers_master.csv`
2. `orders_master.csv`
3. `products_master.csv`
4. `order_items_master.csv`
5. `master.csv` (all four tables joined at the line-item level, 37 columns total)