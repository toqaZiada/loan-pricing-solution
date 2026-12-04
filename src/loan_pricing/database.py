from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path

import pandas as pd


SHEET_MAP = {
    "Loans": "loans",
    "Contract_Terms": "contract_terms",
    "Repayment_Status": "repayment_status",
    "Client_Income": "client_income",
    "Client_Behavior": "client_behavior",
    "Bureau_Score": "bureau_score",
}

RENAME_MAPS = {
    "loans": {"Contract No": "loan_id"},
    "contract_terms": {"Contract No": "loan_id"},
    "repayment_status": {"Contract No": "loan_id"},
}

DATE_COLUMNS = {
    "loans": ["disbursement_date"],
    "contract_terms": ["application_date"],
    "bureau_score": ["iscore_date"],
}

BOOLEAN_COLUMNS = {
    "loans": ["early_repayment_flag"],
    "repayment_status": ["default_flag"],
    "client_behavior": [
        "ever_npl",
        "current_npl",
        "ever_write_off",
        "restructuring_spv",
    ],
}


def _date_to_iso(series: pd.Series) -> pd.Series:
    parsed = pd.to_datetime(series, errors="coerce")
    return parsed.dt.strftime("%Y-%m-%d").where(parsed.notna(), None)


def _normalise_boolean(series: pd.Series) -> pd.Series:
    mapping = {
        True: 1,
        False: 0,
        "TRUE": 1,
        "FALSE": 0,
        "=TRUE()": 1,
        "=FALSE()": 0,
        1: 1,
        0: 0,
    }
    return series.map(mapping).astype("Int64")


def read_source_workbook(excel_path: Path) -> dict[str, pd.DataFrame]:
    workbook = pd.ExcelFile(excel_path, engine="openpyxl")
    missing = sorted(set(SHEET_MAP) - set(workbook.sheet_names))
    if missing:
        raise ValueError(f"Missing required sheets: {', '.join(missing)}")

    tables: dict[str, pd.DataFrame] = {}
    for sheet_name, table_name in SHEET_MAP.items():
        frame = pd.read_excel(workbook, sheet_name=sheet_name)
        frame = frame.rename(columns=RENAME_MAPS.get(table_name, {}))
        frame.columns = [str(column).strip() for column in frame.columns]
        tables[table_name] = frame
    return tables


def _build_identity(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    loans = tables["loans"]
    pairs = loans.loc[:, ["cust_id", "nid"]].dropna().drop_duplicates()
    if pairs["cust_id"].duplicated().any() or pairs["nid"].duplicated().any():
        raise ValueError("cust_id and nid are not a one-to-one mapping in Loans.")

    known_customers = set(pairs["cust_id"])
    known_nids = set(pairs["nid"])
    extra_customers = sorted(
        set(tables["client_behavior"]["cust_id"].dropna()) - known_customers
    )
    extra_nids = sorted(
        (
            set(tables["client_income"]["nid"].dropna())
            | set(tables["bureau_score"]["nid"].dropna())
        )
        - known_nids
    )
    customer_rows = pd.DataFrame({"cust_id": extra_customers, "nid": None})
    nid_rows = pd.DataFrame({"cust_id": None, "nid": extra_nids})
    return pd.concat([pairs, customer_rows, nid_rows], ignore_index=True)


def _add_issue(
    issues: list[dict[str, object]],
    table_name: str,
    issue_type: str,
    severity: str,
    row_count: int,
    details: str,
) -> None:
    issues.append(
        {
            "table_name": table_name,
            "issue_type": issue_type,
            "severity": severity,
            "row_count": int(row_count),
            "details": details,
        }
    )


def _prepare_tables(
    tables: dict[str, pd.DataFrame],
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, list[dict[str, object]]]:
    prepared = {name: frame.copy() for name, frame in tables.items()}
    issues: list[dict[str, object]] = []

    loans = prepared["loans"]
    missing_loan_id = int(loans["loan_id"].isna().sum())
    if missing_loan_id:
        _add_issue(
            issues,
            "loans",
            "missing_primary_key",
            "Critical",
            missing_loan_id,
            "Rows without loan_id were quarantined from canonical tables.",
        )
    prepared["loans"] = loans.loc[loans["loan_id"].notna()].copy()
    valid_loans = set(prepared["loans"]["loan_id"])

    for child_name in ("contract_terms", "repayment_status"):
        child = prepared[child_name]
        orphan_mask = ~child["loan_id"].isin(valid_loans)
        orphan_count = int(orphan_mask.sum())
        if orphan_count:
            _add_issue(
                issues,
                child_name,
                "orphan_foreign_key",
                "High",
                orphan_count,
                "Rows without a matching canonical loan were quarantined.",
            )
            prepared[child_name] = child.loc[~orphan_mask].copy()

    for table_name, frame in prepared.items():
        for column in DATE_COLUMNS.get(table_name, []):
            frame[column] = _date_to_iso(frame[column])
        for column in BOOLEAN_COLUMNS.get(table_name, []):
            frame[column] = _normalise_boolean(frame[column])

    identity = _build_identity(prepared)
    return prepared, identity, issues


def load_workbook_to_sqlite(
    excel_path: str | Path,
    database_path: str | Path,
    schema_path: str | Path,
) -> dict[str, object]:
    excel_path = Path(excel_path).resolve()
    database_path = Path(database_path).resolve()
    schema_path = Path(schema_path).resolve()
    if not excel_path.exists():
        raise FileNotFoundError(f"Source workbook not found: {excel_path}")

    tables = read_source_workbook(excel_path)
    source_counts = {name: int(len(frame)) for name, frame in tables.items()}
    prepared, identity, issues = _prepare_tables(tables)

    database_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = database_path.with_suffix(database_path.suffix + ".tmp")
    if temporary_path.exists():
        temporary_path.unlink()

    connection = sqlite3.connect(temporary_path)
    try:
        connection.execute("PRAGMA foreign_keys = ON")
        connection.executescript(schema_path.read_text(encoding="utf-8"))
        identity.to_sql("borrower_identity", connection, if_exists="append", index=False)
        for table_name in (
            "loans",
            "contract_terms",
            "repayment_status",
            "client_income",
            "client_behavior",
            "bureau_score",
        ):
            prepared[table_name].to_sql(
                table_name,
                connection,
                if_exists="append",
                index=False,
                chunksize=5_000,
            )
        if issues:
            pd.DataFrame(issues).to_sql(
                "data_quality_issues", connection, if_exists="append", index=False
            )
        foreign_key_errors = connection.execute("PRAGMA foreign_key_check").fetchall()
        if foreign_key_errors:
            raise RuntimeError(
                "Foreign-key validation failed: " + json.dumps(foreign_key_errors[:10])
            )
        connection.commit()
    except Exception:
        connection.rollback()
        connection.close()
        if temporary_path.exists():
            temporary_path.unlink()
        raise
    else:
        connection.close()

    os.replace(temporary_path, database_path)
    return {
        "source_file": excel_path.name,
        "source_counts": source_counts,
        "canonical_counts": {
            **{name: int(len(frame)) for name, frame in prepared.items()},
            "borrower_identity": int(len(identity)),
        },
        "load_issues": issues,
        "database_path": str(database_path),
    }


def read_model_view(database_path: str | Path) -> pd.DataFrame:
    with sqlite3.connect(database_path) as connection:
        frame = pd.read_sql_query("SELECT * FROM model_dataset", connection)
    for column in ("application_date", "disbursement_date", "iscore_date"):
        frame[column] = pd.to_datetime(frame[column], errors="coerce")
    return frame

