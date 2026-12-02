import pandas as pd
import numpy as np
import os
import standardizer as std
import missing_data as missing
import normalizer as nrm

"""
Finds exact duplicates, ignoring id, and maps dropped id's to the surviving id
"""


def find_duplicate_mapping(df, id_col):
    # Gets all the columns except the primary key
    check_cols = [col for col in df.columns if col != id_col]

    # Group by all other columns to find duplicates
    grouped = df.groupby(check_cols, dropna=False)[id_col].apply(list)

    mapping = {}
    for id_list in grouped:
        if len(id_list) > 1:
            surviving_id = id_list[0]
            # Map all subsequent dropped ID's to the first one
            for dropped_id in id_list[1:]:
                mapping[dropped_id] = surviving_id

    return mapping


"""
Drops exact duplicates, ignoring id, and prints the count for the report
"""


def apply_dedup(df, id_col):
    check_cols = [col for col in df.columns if col != id_col]
    rows_before = len(df)

    df_clean = df.drop_duplicates(subset=check_cols, keep='first').copy()

    rows_after = len(df_clean)
    dropped_count = rows_before - rows_after
    print(f"Dropped {dropped_count} duplicate rows")

    return df_clean


"""
Updates foreign keys in the child table using the mapping dictionary
"""


def remap_children(child_df, fk_col, mapping):
    child_df_clean = child_df.copy()
    if not mapping:
        return child_df_clean
    # Replaces old dropped id's with the surviving id
    child_df_clean[fk_col] = child_df_clean[fk_col].replace(mapping)
    return child_df_clean


"""
Adds a -1 placeholder order if there are orphan order items
"""


def add_unknown_order(orders_df, order_items_df):
    valid_orders = orders_df['order_id'].unique()

    order_items_df_clean = order_items_df.copy()
    orphan_mask = ~order_items_df_clean['order_id'].isin(valid_orders)
    order_items_df_clean.loc[orphan_mask, 'order_id'] = -1

    # Only add the placeholder order if orphan order items actually exist
    if orphan_mask.any() and -1 not in valid_orders:
        unknown_order = {
            'order_id': -1,
            'customer_id': -1,
            'order_date': '1900-01-01',
            'ship_date': '1900-01-01',
            'sales_amount': np.nan,
            'tax_amount': np.nan,
            'discount': np.nan
        }
        unknown_df = pd.DataFrame([unknown_order])
        if orders_df.empty:
            orders_df_clean = unknown_df.copy()
        else:
            orders_df_clean = pd.concat(
                [orders_df, unknown_df], ignore_index=True)
    else:
        orders_df_clean = orders_df.copy()

    return orders_df_clean, order_items_df_clean


"""
Adds a -1 placeholder customer and updates orphan orders
"""


def add_unknown_customer(customers_df, orders_df):
    valid_customers = customers_df['customer_id'].unique()

    orders_df_clean = orders_df.copy()
    orphan_mask = ~orders_df_clean['customer_id'].isin(valid_customers)
    orders_df_clean.loc[orphan_mask, 'customer_id'] = -1

    # Only add the placeholder customer if orphan orders exist and -1 isn't already there
    if orphan_mask.any() and -1 not in valid_customers:
        # The state is set to NY so that it survives the dictionary mapping
        unknown_cust = {
            'customer_id': -1,
            'first_name': 'Unknown',
            'last_name': 'Unknown',
            'email': 'unknown@missing.local',
            'phone': '0000000000',
            'city': 'Unknown',
            'state': 'NY',
            'zip_code': 0,
            'signup_date': '1900-01-01'
        }
        unknown_df = pd.DataFrame([unknown_cust])
        if customers_df.empty:
            customers_df_clean = unknown_df.copy()
        else:
            customers_df_clean = pd.concat(
                [customers_df, unknown_df], ignore_index=True)
    else:
        customers_df_clean = customers_df.copy()

    return customers_df_clean, orders_df_clean


"""
Adds a -1 placeholder product and updates orphan order items
"""


def add_unknown_product(products_df, order_items_df):
    valid_products = products_df['product_id'].unique()

    order_items_df_clean = order_items_df.copy()
    orphan_mask = ~order_items_df_clean['product_id'].isin(valid_products)
    order_items_df_clean.loc[orphan_mask, 'product_id'] = -1

    if orphan_mask.any() and -1 not in valid_products:
        unknown_prod = {
            'product_id': -1,
            'category': 'Unknown',
            'subcategory': 'Unknown',
            'brand': 'Unknown',
            'unit_price': 0.0
        }
        unknown_df = pd.DataFrame([unknown_prod])
        if products_df.empty:
            products_df_clean = unknown_df.copy()
        else:
            products_df_clean = pd.concat(
                [products_df, unknown_df], ignore_index=True)
    else:
        products_df_clean = products_df.copy()

    return products_df_clean, order_items_df_clean


"""
Combines all four cleaned tables into one master dataset
"""


def build_master_dataset(customers_df, orders_df, products_df, order_items_df):
    # Renames the three is_outlier columns so they don't collide during merges
    orders_renamed = orders_df.rename(
        columns={'is_outlier': 'order_sales_is_outlier'})
    products_renamed = products_df.rename(
        columns={'is_outlier': 'product_price_is_outlier'})
    items_renamed = order_items_df.rename(
        columns={'is_outlier': 'item_qty_is_outlier'})

    # Left join starting from order_items 
    master_df = items_renamed.merge(orders_renamed, on='order_id', how='left')
    master_df = master_df.merge(customers_df, on='customer_id', how='left')
    master_df = master_df.merge(products_renamed, on='product_id', how='left')

    # Clean and grouped column order
    master_cols = [
        'order_item_id', 'order_id', 'product_id', 'customer_id',
        'order_date', 'ship_date', 'signup_date',
        'first_name', 'last_name', 'email', 'phone', 'city', 'state', 'zip_code',
        'category', 'subcategory', 'brand', 'unit_price',
        'quantity', 'sales_amount', 'tax_amount', 'discount',
        'email_is_placeholder', 'ship_before_order_flag',
        'non_positive_price_flag', 'non_positive_qty_flag',
        'negative_sales_flag', 'negative_tax_flag', 'discount_exceeds_sale_flag',
        'order_sales_is_outlier', 'product_price_is_outlier', 'item_qty_is_outlier',
        'sales_amount_normalized', 'tax_amount_normalized', 'discount_normalized',
        'unit_price_normalized', 'quantity_normalized'
    ]

    return master_df[master_cols]


"""Main runner script to assemble everything"""


def run_cleaning_pipeline(raw_dir, output_dir):
    print("Starting pipeline...")

    # Loads raw data
    customers = pd.read_csv(os.path.join(raw_dir, "customers_large.csv"))
    products = pd.read_csv(os.path.join(raw_dir, "products_large.csv"))
    orders = pd.read_csv(os.path.join(raw_dir, "orders_large.csv"))
    order_items = pd.read_csv(os.path.join(raw_dir, "order_items_large.csv"))

    # Role D: preserve the Phase 1 IQR reference before deduplication changes it.
    outlier_references = {
        "orders": orders[["sales_amount"]].copy(),
        "products": products[["product_id", "unit_price"]].copy(),
        "order_items": order_items[["quantity"]].copy(),
    }

    # Role A here

    # Maps customer and product duplicates before dropping them
    cust_mapping = find_duplicate_mapping(customers, 'customer_id')
    prod_mapping = find_duplicate_mapping(products, 'product_id')

    # Updates the child tables so they don't get orphaned
    orders = remap_children(orders, 'customer_id', cust_mapping)
    order_items = remap_children(order_items, 'product_id', prod_mapping)

    # Maps order duplicates after customer remapping, then updates order_items
    ord_mapping = find_duplicate_mapping(orders, 'order_id')
    order_items = remap_children(order_items, 'order_id', ord_mapping)

    # Actually drop the duplicates now that children are safe
    print("Customers deduplication:")
    customers = apply_dedup(customers, 'customer_id')
    print("Products deduplication:")
    products = apply_dedup(products, 'product_id')
    print("Orders deduplication:")
    orders = apply_dedup(orders, 'order_id')
    print("Order Items deduplication:")
    order_items = apply_dedup(order_items, 'order_item_id')

    # Handles orphans by routing them to ID -1 
    orders, order_items = add_unknown_order(orders, order_items)
    customers, orders = add_unknown_customer(customers, orders)
    products, order_items = add_unknown_product(products, order_items)

    # Role B
    customers = missing.handle_missing_emails(customers)
    orders = missing.handle_date_logic(orders)
    customers = missing.standardize_all_dates(customers, ['signup_date'])
    orders = missing.standardize_all_dates(orders, ['order_date', 'ship_date'])

    # Role C
    customers = std.standardize_states(customers)
    customers = std.standardize_phones(customers)
    customers = std.standardize_text(customers)
    products = std.standardize_categories(products)

    # Role D: preserve signed amounts and row add only flags/derived metrics
    order_items, products = nrm.flag_invalid_quantities_and_prices(
        order_items, products)
    orders = nrm.flag_financial_anomalies(orders)
    orders = nrm.flag_outliers(
        orders, ["sales_amount"], reference_df=outlier_references["orders"])
    products = nrm.flag_outliers(
        products, ["unit_price"], reference_df=outlier_references["products"])
    order_items = nrm.flag_outliers(
        order_items, ["quantity"], reference_df=outlier_references["order_items"])
    orders = nrm.normalize_metrics(
        orders, ["sales_amount", "tax_amount", "discount"])
    products = nrm.normalize_metrics(products, ["unit_price"])
    order_items = nrm.normalize_metrics(order_items, ["quantity"])

    # Builds the master dataset
    master = build_master_dataset(customers, orders, products, order_items)

    # Make the new table files
    os.makedirs(output_dir, exist_ok=True)

    customers.to_csv(os.path.join(output_dir, "customers_master.csv"), index=False)
    products.to_csv(os.path.join(output_dir, "products_master.csv"), index=False)
    orders.to_csv(os.path.join(output_dir, "orders_master.csv"), index=False)
    order_items.to_csv(os.path.join(output_dir, "order_items_master.csv"), index=False)
    master.to_csv(os.path.join(output_dir, "master.csv"), index=False)

    print("Pipeline complete. Clean master files saved.")

    return customers, orders, products, order_items, master


if __name__ == "__main__":
    cust, ords, prods, items, master = run_cleaning_pipeline('data', 'output')

    orders_to_unknown = len(ords[ords['customer_id'] == -1])
    items_to_unknown = len(items[items['product_id'] == -1])
    items_to_unknown_order = len(items[items['order_id'] == -1])
    print(f"Orders mapped to Unknown Customer (-1): {orders_to_unknown}")
    print(f"Items mapped to Unknown Product (-1): {items_to_unknown}")
    print(f"Items mapped to Unknown Order (-1): {items_to_unknown_order}")

    cust_orphans = len(ords[~ords['customer_id'].isin(cust['customer_id'])])
    prod_orphans = len(items[~items['product_id'].isin(prods['product_id'])])
    ord_orphans = len(items[~items['order_id'].isin(ords['order_id'])])
    print(f"Remaining Customer Orphans: {cust_orphans} (Should be 0)")
    print(f"Remaining Product Orphans: {prod_orphans} (Should be 0)")
    print(f"Remaining Order Orphans: {ord_orphans} (Should be 0)")
    print(f"Master dataset shape: {master.shape}")
