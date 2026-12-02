import pandas as pd
import numpy as np

# Added all the states just in case
STATE_MAP = {
    "ALABAMA": "AL",
    "ALASKA": "AK",
    "ARIZONA": "AZ",
    "ARKANSAS": "AR",
    "CALIFORNIA": "CA",
    "COLORADO": "CO",
    "CONNECTICUT": "CT",
    "DELAWARE": "DE",
    "FLORIDA": "FL",
    "GEORGIA": "GA",
    "HAWAII": "HI",
    "IDAHO": "ID",
    "ILLINOIS": "IL",
    "INDIANA": "IN",
    "IOWA": "IA",
    "KANSAS": "KS",
    "KENTUCKY": "KY",
    "LOUISIANA": "LA",
    "MAINE": "ME",
    "MARYLAND": "MD",
    "MASSACHUSETTS": "MA",
    "MICHIGAN": "MI",
    "MINNESOTA": "MN",
    "MISSISSIPPI": "MS",
    "MISSOURI": "MO",
    "MONTANA": "MT",
    "NEBRASKA": "NE",
    "NEVADA": "NV",
    "NEW HAMPSHIRE": "NH",
    "NEW JERSEY": "NJ",
    "NEW MEXICO": "NM",
    "NEW YORK": "NY",
    "NORTH CAROLINA": "NC",
    "NORTH DAKOTA": "ND",
    "OHIO": "OH",
    "OKLAHOMA": "OK",
    "OREGON": "OR",
    "PENNSYLVANIA": "PA",
    "RHODE ISLAND": "RI",
    "SOUTH CAROLINA": "SC",
    "SOUTH DAKOTA": "SD",
    "TENNESSEE": "TN",
    "TEXAS": "TX",
    "UTAH": "UT",
    "VERMONT": "VT",
    "VIRGINIA": "VA",
    "WASHINGTON": "WA",
    "WEST VIRGINIA": "WV",
    "WISCONSIN": "WI",
    "WYOMING": "WY",
    "DISTRICT OF COLUMBIA": "DC"
}

# Adjusted the functions below so that they can handle the new list of states btw
def standardize_states(customers_df):
    customers_df["state"] = (
        customers_df["state"]
        .astype("string")
        .str.strip()
        .str.upper()
        .str.replace(".", "", regex=False)
        .str.replace(r"\s+", " ", regex=True)
    )
    customers_df["state"] = customers_df["state"].replace(STATE_MAP)
    return customers_df


def standardize_phones(customers_df):
    customers_df["phone"] = customers_df["phone"].astype("string").str.replace(r"\D", "", regex=True)
    return customers_df


def standardize_categories(products_df):
    products_df["category"] = (
        products_df["category"]
        .astype("string")
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
        .str.title()
    )
    products_df["category"] = products_df["category"].replace("Electornics", "Electronics")

    products_df["subcategory"] = (
        products_df["subcategory"]
        .astype("string")
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
        .str.title()
    )
    products_df["brand"] = (
        products_df["brand"]
        .astype("string")
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
    )

    return products_df


def standardize_text(customers_df):
    for col in ["first_name", "last_name", "city"]:
        customers_df[col] = (
            customers_df[col]
            .astype("string")
            .str.strip()
            .str.replace(r"\s+", " ", regex=True)
            .str.title()
        )

    customers_df["email"] = customers_df["email"].astype("string").str.strip().str.lower()

    return customers_df
