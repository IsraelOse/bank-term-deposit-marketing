"""Independent verification for real UCI bank-full.csv and Part 1 exports.

Usage from the working directory containing notebook-generated files:
    python verify_outputs.py

Checks the source, derived CSVs, analytical segment tables and charts. If MySQL
credentials are present in .env, also checks MySQL raw/curated counts and join.
NO SQLite backend is used by this verification script.
"""
import os
import json
import hashlib
import re

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL

RAW_COLUMNS = ["age", "job", "marital", "education", "default", "balance", "housing", "loan",
               "contact", "day", "month", "duration", "campaign", "pdays", "previous", "poutcome", "y"]
SOURCE = "bank-full.csv"
EXPORT = "bank_marketing_tableau.csv"
PRECALL = "bank_marketing_precall.csv"


def require(name):
    if not os.path.isfile(name):
        raise FileNotFoundError(f"Missing required output: {name}. Run all notebook cells first.")


def main():
    for name in [SOURCE, EXPORT, PRECALL, "source_manifest.json", "analysis_quality_gate.json",
                 "preliminary_hypothesis_tests.csv", "data_dictionary.csv", "business_kpis.csv"]:
        require(name)
    # Phase 6 refinements: new parameter-contrast, correlation and transformation outputs.
    for name in ["part1_parameter_contrasts.csv", "numeric_outcome_associations.csv",
                 "spearman_correlation_matrix.csv",
                 "figure_11_h1_h2_parameter_effects.png",
                 "figure_12_balance_transformation_diagnostic.png",
                 "figure_13_correlations_by_timing.png"]:
        require(name)
    contrast = pd.read_csv("part1_parameter_contrasts.csv")
    assert len(contrast) == 2 and contrast["hypothesis"].str.startswith(("H1", "H2")).all()
    assert (contrast["ci95_high_pp"] > contrast["ci95_low_pp"]).all()
    corr = pd.read_csv("numeric_outcome_associations.csv")
    assert "spearman_rho" in corr.columns and corr["spearman_rho"].between(-1, 1).all()

    with open(SOURCE, "rb") as f:
        source_bytes = f.read()
    sha = hashlib.sha256(source_bytes).hexdigest()
    with open("source_manifest.json", encoding="utf-8") as f:
        manifest = json.load(f)
    with open("analysis_quality_gate.json", encoding="utf-8") as f:
        audit = json.load(f)
    assert sha == manifest["sha256"] == audit["original_sha256"], "Source hash differs"

    raw = pd.read_csv(SOURCE, sep=";")
    curated = pd.read_csv(EXPORT, encoding="utf-8-sig")
    precall = pd.read_csv(PRECALL)
    assert raw.columns.tolist() == RAW_COLUMNS, "Source columns don't match UCI bank-full.csv"
    assert raw.shape == (45211, 17), "Incorrect source size/version"
    assert raw["y"].eq("yes").sum() == 5289, "Unexpected UCI subscription count"
    assert len(curated) == len(precall) == 45211, "One or more exports lose records"
    assert curated["record_id"].is_unique and precall["record_id"].is_unique
    assert sorted(curated["record_id"].tolist()) == list(range(1, 45212))
    assert curated["subscription_flag"].isin([0, 1]).all()
    assert int(curated["subscription_flag"].sum()) == 5289
    assert int(precall["subscription_flag"].sum()) == 5289
    assert int((curated["pdays"] == -1).sum()) == int((raw["pdays"] == -1).sum())
    for field in RAW_COLUMNS:
        pd.testing.assert_series_equal(curated[field], raw[field], check_names=False, check_dtype=False)
    assert ((curated["y"] == "yes").astype(int) == curated["subscription_flag"]).all()
    for field in ["duration", "campaign", "month", "day", "contact", "y", "subscription_label"]:
        assert field not in precall, f"Leakage in pre-call export: {field}"
    assert audit["records"] == 45211 and audit["subscriptions"] == 5289

    test_df = pd.read_csv("preliminary_hypothesis_tests.csv")
    assert set(test_df["hypothesis"]) == {"H1", "H2"}, "Part 1 should not claim to test H3"
    assert len(test_df) == 4, "Expected four preliminary association tests"
    assert test_df["p_value_bh"].between(0, 1).all(), "Invalid adjusted p-values"
    figure_names = audit["figures_created"]
    assert len(figure_names) == 10
    for filename in figure_names:
        require(filename)
    for k in ["job", "age", "balance", "housing", "loan", "loan_combination",
              "previous_outcome", "education", "campaign", "month", "contact"]:
        name = f"segment_{k}.csv"
        require(name)
        table = pd.read_csv(name)
        assert int(table["records"].sum()) == 45211, f"Segment denominator mismatch: {name}"
        assert int(table["subscriptions"].sum()) == 5289, f"Segment outcome mismatch: {name}"

    print("PASS: SHA-256, official UCI counts, schema, original-field equality, class labels,")
    print("      11 segment tables, 4 statistical tests, 10 figures, and pre-call exclusions.")

    load_dotenv()
    user = os.getenv("MYSQL_USER", "").strip()
    password = os.getenv("MYSQL_PASSWORD")
    if user and password is not None:
        host = os.getenv("MYSQL_HOST", "localhost")
        port = int(os.getenv("MYSQL_PORT", "3306"))
        database = os.getenv("MYSQL_DATABASE", "bank_term_deposit")
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", database):
            raise ValueError("Invalid configured database")
        engine = create_engine(URL.create("mysql+pymysql", username=user, password=password,
                                           host=host, port=port, database=database),pool_pre_ping=True)
        query = """
        SELECT COUNT(*) AS n_rows, COUNT(DISTINCT r.record_id) AS n_ids,
               SUM(CASE WHEN r.y='yes' THEN 1 ELSE 0 END) AS n_subs,
               SUM(CASE WHEN r.y<>c.y OR r.balance<>c.balance THEN 1 ELSE 0 END) AS mismatches
        FROM bank_marketing_raw AS r JOIN bank_marketing_tableau AS c
          ON r.record_id=c.record_id
        """
        with engine.connect() as conn:
            result = conn.execute(text(query)).mappings().one()
        assert int(result["n_rows"]) == 45211
        assert int(result["n_ids"]) == 45211
        assert int(result["n_subs"]) == 5289
        assert int(result["mismatches"]) == 0
        print("PASS: LIVE MySQL raw/curated JOIN, row IDs, subscription totals and source fields.")
    else:
        print("MySQL validation not run: configure .env to enable live server checks.")
    print("All applicable verification checks PASSED.")


if __name__ == "__main__":
    main()
