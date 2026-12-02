import argparse
import os
import numpy as np
import pandas as pd

import integration as integ
import missing_data as missing
import standardizer as std
import normalizer as nrm

MISSING_STRINGS = ["", "NULL", "N/A", "NONE", "-"]


"""
Finds the 4 raw csv files in an input folder
"""
def find_input_files(input_dir):
    file_options = {
        "customers": ["customers_large.csv", "customers.csv"],
        "orders": ["orders_large.csv", "orders.csv"],
        "products": ["products_large.csv", "products.csv"],
        "order_items": ["order_items_large.csv", "order_items.csv"],
    }

    found_paths = {}
    for table_name, candidates in file_options.items():
        matched_path = None
        for filename in candidates:
            full_path = os.path.join(input_dir, filename)
            if os.path.exists(full_path):
                matched_path = full_path
                break

        if matched_path is None:
            raise FileNotFoundError(
                f"Could not find {table_name} CSV in '{input_dir}'. "
                f"Expected one of: {candidates}"
            )
        found_paths[table_name] = matched_path

    return found_paths


"""
Loads a raw csv
"""
def load_raw_csv(file_path):
    df = pd.read_csv(file_path, na_values=MISSING_STRINGS, keep_default_na=True)

    # Catch placeholders that have extra spaces or lowercase letters
    text_cols = df.select_dtypes(include=["object", "string"]).columns
    for col in text_cols:
        cleaned_check = df[col].astype(str).str.strip().str.upper()
        is_placeholder = df[col].notna() & cleaned_check.isin(MISSING_STRINGS)
        if is_placeholder.any():
            df.loc[is_placeholder, col] = np.nan

    return df


"""
Collects data quality counts for a snapshot 
"""
def get_quality_stats(customers, orders, products, order_items):
    stats = {}

    # Row counts
    stats["customers_rows"] = len(customers)
    stats["orders_rows"] = len(orders)
    stats["products_rows"] = len(products)
    stats["order_items_rows"] = len(order_items)

    # Missing counts on the key fields that had nulls
    stats["missing_emails"] = int(customers["email"].isna().sum())
    stats["missing_order_dates"] = int(orders["order_date"].isna().sum())

    # Exact duplicate counts (ignoring primary ID)
    cust_cols = [c for c in customers.columns if c != "customer_id"]
    ord_cols = [c for c in orders.columns if c != "order_id"]
    prod_cols = [c for c in products.columns if c != "product_id"]
    item_cols = [c for c in order_items.columns if c != "order_item_id"]

    # Ignore -1 placeholder links in order_items so different unknown products don't look like duplicates
    real_items = order_items[
        (order_items["product_id"] != -1) & (order_items["order_id"] != -1)
    ]

    stats["customers_dups"] = int(customers.duplicated(subset=cust_cols).sum())
    stats["orders_dups"] = int(orders.duplicated(subset=ord_cols).sum())
    stats["products_dups"] = int(products.duplicated(subset=prod_cols).sum())
    stats["order_items_dups"] = int(real_items.duplicated(subset=item_cols).sum())

    # Referential integrity (orphan counts)
    stats["order_cust_orphans"] = int(
        (~orders["customer_id"].isin(customers["customer_id"])).sum()
    )
    stats["item_ord_orphans"] = int(
        (~order_items["order_id"].isin(orders["order_id"])).sum()
    )
    stats["item_prod_orphans"] = int(
        (~order_items["product_id"].isin(products["product_id"])).sum()
    )

    # Categorical cardinalities (to show standardization improvements)
    stats["unique_states"] = int(customers["state"].nunique(dropna=True))
    stats["unique_categories"] = int(products["category"].nunique(dropna=True))

    # Count non placeholder categories too if -1 was added
    if "product_id" in products.columns:
        real_products = products[products["product_id"] != -1]
        stats["unique_real_categories"] = int(
            real_products["category"].nunique(dropna=True)
        )
    else:
        stats["unique_real_categories"] = stats["unique_categories"]

    return stats


"""
Checks that all cleaned tables and master.csv pass basic quality rules
"""
def validate_outputs(customers, orders, products, order_items, master):
    # Checks for remaining exact duplicates in each master table
    real_items = order_items[
        (order_items["product_id"] != -1) & (order_items["order_id"] != -1)
    ]
    tables_to_check = [
        ("customers", customers, "customer_id"),
        ("orders", orders, "order_id"),
        ("products", products, "product_id"),
        ("order_items", real_items, "order_item_id"),
    ]
    for name, df, id_col in tables_to_check:
        check_cols = [c for c in df.columns if c != id_col]
        dup_count = int(df.duplicated(subset=check_cols).sum())
        assert dup_count == 0, f"{name} still has {dup_count} duplicate rows"

    # Check for remaining orphan foreign keys
    cust_orphans = int((~orders["customer_id"].isin(customers["customer_id"])).sum())
    ord_orphans = int((~order_items["order_id"].isin(orders["order_id"])).sum())
    prod_orphans = int((~order_items["product_id"].isin(products["product_id"])).sum())

    assert cust_orphans == 0, f"Found {cust_orphans} orphan customer_ids in orders"
    assert ord_orphans == 0, f"Found {ord_orphans} orphan order_ids in order_items"
    assert prod_orphans == 0, f"Found {prod_orphans} orphan product_ids in order_items"

    # Check master.csv shape and key ID columns
    assert len(master) == len(order_items), (
        f"master row count ({len(master)}) does not match order_items ({len(order_items)})"
    )
    assert len(master.columns) == 37, f"Expected 37 columns in master, got {len(master.columns)}"

    for id_col in ["order_item_id", "order_id", "product_id", "customer_id"]:
        null_ids = int(master[id_col].isna().sum())
        assert null_ids == 0, f"master.{id_col} has {null_ids} missing values"

    # Checks all normalized columns stay within (0, 1) 
    norm_cols = [
        "sales_amount_normalized",
        "tax_amount_normalized",
        "discount_normalized",
        "unit_price_normalized",
        "quantity_normalized",
    ]
    for col in norm_cols:
        valid_vals = master[col].dropna()
        if len(valid_vals) > 0:
            assert valid_vals.min() >= 0.0 and valid_vals.max() <= 1.0, (
                f"master.{col} has values outside [0, 1]"
            )

    # Checks dates follow YYYY-MM-DD format
    iso_pattern = r"^\d{4}-\d{2}-\d{2}$"
    for col in ["order_date", "ship_date", "signup_date"]:
        non_null_dates = master[col].dropna().astype(str)
        if len(non_null_dates) > 0:
            bad_dates = (~non_null_dates.str.match(iso_pattern)).sum()
            assert bad_dates == 0, f"master.{col} has {bad_dates} dates not in YYYY-MM-DD format"

    # Check state codes are valid 
    valid_states = set(std.STATE_MAP.values())
    non_null_states = customers["state"].dropna().astype(str)
    if len(non_null_states) > 0:
        bad_states = (~non_null_states.isin(valid_states)).sum()
        assert bad_states == 0, f"customers.state has {bad_states} invalid state values"

    print("All validation checks passed! woooo")


"""
Prints a before and after summary to the terminal
"""
def print_quality_summary(before, after, master):
    print("\n--- Quality Improvements Summary (Before -> After) ---")
    print(f"Customers rows:        {before['customers_rows']} -> {after['customers_rows']}")
    print(f"Orders rows:           {before['orders_rows']} -> {after['orders_rows']}")
    print(f"Products rows:         {before['products_rows']} -> {after['products_rows']}")
    print(f"Order Items rows:      {before['order_items_rows']} -> {after['order_items_rows']}")
    print(f"Master dataset shape:  {master.shape[0]} rows x {master.shape[1]} columns")
    print("")
    print(f"Missing emails:        {before['missing_emails']} -> {after['missing_emails']}")
    print(f"Missing order dates:   {before['missing_order_dates']} -> {after['missing_order_dates']}")
    print(f"Customer duplicates:   {before['customers_dups']} -> {after['customers_dups']}")
    print(f"Order duplicates:      {before['orders_dups']} -> {after['orders_dups']}")
    print(f"Product duplicates:    {before['products_dups']} -> {after['products_dups']}")
    print(f"Order Item duplicates: {before['order_items_dups']} -> {after['order_items_dups']}")
    print(f"Orphan customer IDs:   {before['order_cust_orphans']} -> {after['order_cust_orphans']}")
    print(f"Orphan order IDs:      {before['item_ord_orphans']} -> {after['item_ord_orphans']}")
    print(f"Orphan product IDs:    {before['item_prod_orphans']} -> {after['item_prod_orphans']}")
    print(f"Unique states:         {before['unique_states']} -> {after['unique_states']}")
    print(
        f"Unique categories:     {before['unique_categories']} -> "
        f"{after['unique_categories']} ({after['unique_real_categories']} excluding Unknown)"
    )


"""
Runs the integration pipeline
"""
def run_pipeline(input_dir, output_dir):
    print("Starting Phase 3 pipeline...")

    # Detects and load raw csv files
    paths = find_input_files(input_dir)
    customers = load_raw_csv(paths["customers"])
    orders = load_raw_csv(paths["orders"])
    products = load_raw_csv(paths["products"])
    order_items = load_raw_csv(paths["order_items"])

    # Capture raw stats before anything is modified
    before_stats = get_quality_stats(customers, orders, products, order_items)

    # preserves phase 1 IQR reference distributions before deduplication
    outlier_references = {
        "orders": orders[["sales_amount"]].copy(),
        "products": products[["product_id", "unit_price"]].copy(),
        "order_items": order_items[["quantity"]].copy(),
    }

    # Format and text standardization before deduplication so typos don't hide duplicates
    customers = std.standardize_states(customers)
    customers = std.standardize_phones(customers)
    customers = std.standardize_text(customers)
    products = std.standardize_categories(products)
    customers = missing.standardize_all_dates(customers, ["signup_date"])
    orders = missing.standardize_all_dates(orders, ["order_date", "ship_date"])

    # Deduplicate all tables and remap foreign keys first
    cust_mapping = integ.find_duplicate_mapping(customers, "customer_id")
    prod_mapping = integ.find_duplicate_mapping(products, "product_id")

    orders = integ.remap_children(orders, "customer_id", cust_mapping)
    order_items = integ.remap_children(order_items, "product_id", prod_mapping)

    ord_mapping = integ.find_duplicate_mapping(orders, "order_id")
    order_items = integ.remap_children(order_items, "order_id", ord_mapping)

    print("Customers deduplication:")
    customers = integ.apply_dedup(customers, "customer_id")
    print("Products deduplication:")
    products = integ.apply_dedup(products, "product_id")
    print("Orders deduplication:")
    orders = integ.apply_dedup(orders, "order_id")
    print("Order Items deduplication:")
    order_items = integ.apply_dedup(order_items, "order_item_id")

    # Repair orphan foreign keys with -1 placeholder rows (if needed)
    orders, order_items = integ.add_unknown_order(orders, order_items)
    customers, orders = integ.add_unknown_customer(customers, orders)
    products, order_items = integ.add_unknown_product(products, order_items)

    # Missing data treatment and date logic
    customers = missing.handle_missing_emails(customers)
    orders = missing.handle_date_logic(orders)
    orders = missing.standardize_all_dates(orders, ["order_date", "ship_date"])

    # Numeric anomaly flags, IQR outlier flags, and min max normalization
    order_items, products = nrm.flag_invalid_quantities_and_prices(
        order_items, products
    )
    orders = nrm.flag_financial_anomalies(orders)
    orders = nrm.flag_outliers(
        orders, ["sales_amount"], reference_df=outlier_references["orders"]
    )
    products = nrm.flag_outliers(
        products, ["unit_price"], reference_df=outlier_references["products"]
    )
    order_items = nrm.flag_outliers(
        order_items, ["quantity"], reference_df=outlier_references["order_items"]
    )
    orders = nrm.normalize_metrics(
        orders, ["sales_amount", "tax_amount", "discount"]
    )
    products = nrm.normalize_metrics(products, ["unit_price"])
    order_items = nrm.normalize_metrics(order_items, ["quantity"])

    # Combines into master.csv
    master = integ.build_master_dataset(customers, orders, products, order_items)

    # Validate results before saving files
    after_stats = get_quality_stats(customers, orders, products, order_items)
    validate_outputs(customers, orders, products, order_items, master)

    # Saves all 5 clean CSV files
    os.makedirs(output_dir, exist_ok=True)
    customers.to_csv(os.path.join(output_dir, "customers_master.csv"), index=False)
    products.to_csv(os.path.join(output_dir, "products_master.csv"), index=False)
    orders.to_csv(os.path.join(output_dir, "orders_master.csv"), index=False)
    order_items.to_csv(os.path.join(output_dir, "order_items_master.csv"), index=False)
    master.to_csv(os.path.join(output_dir, "master.csv"), index=False)

    print_quality_summary(before_stats, after_stats, master)
    print(f"\nPipeline complete. All 5 clean files saved to '{output_dir}'.")

    return customers, orders, products, order_items, master


def parse_args():
    parser = argparse.ArgumentParser(
        description="CSCI 521 data cleaning and integration pipeline"
    )
    parser.add_argument(
        "--input-dir",
        default="data",
        help="Folder containing the 4 raw CSV files (default: data)",
    )
    parser.add_argument(
        "--output-dir",
        default="output",
        help="Folder to save the 5 cleaned CSV files (default: output)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_pipeline(args.input_dir, args.output_dir)