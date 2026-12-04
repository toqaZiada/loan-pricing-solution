PRAGMA foreign_keys = ON;

CREATE TABLE borrower_identity (
    borrower_key INTEGER PRIMARY KEY AUTOINCREMENT,
    cust_id TEXT UNIQUE,
    nid TEXT UNIQUE,
    CHECK (cust_id IS NOT NULL OR nid IS NOT NULL)
);

CREATE TABLE loans (
    loan_id TEXT PRIMARY KEY NOT NULL,
    cust_id TEXT NOT NULL,
    nid TEXT NOT NULL,
    loan_amount REAL,
    loan_purpose TEXT NOT NULL,
    interest_rate REAL,
    loan_status TEXT,
    disbursement_date TEXT NOT NULL,
    vintage TEXT NOT NULL,
    region TEXT,
    employment_type TEXT,
    job_sector TEXT,
    early_repayment_flag INTEGER NOT NULL CHECK (early_repayment_flag IN (0, 1)),
    FOREIGN KEY (cust_id) REFERENCES borrower_identity(cust_id),
    FOREIGN KEY (nid) REFERENCES borrower_identity(nid)
);

CREATE TABLE contract_terms (
    loan_id TEXT PRIMARY KEY NOT NULL,
    loan_term_months INTEGER,
    application_date TEXT,
    installment_amount REAL,
    paid_installments REAL,
    outstanding_balance REAL,
    FOREIGN KEY (loan_id) REFERENCES loans(loan_id)
);

CREATE TABLE repayment_status (
    loan_id TEXT PRIMARY KEY NOT NULL,
    days_past_due INTEGER NOT NULL,
    remaining_principal REAL NOT NULL,
    default_flag INTEGER NOT NULL CHECK (default_flag IN (0, 1)),
    FOREIGN KEY (loan_id) REFERENCES loans(loan_id)
);

CREATE TABLE client_income (
    nid TEXT PRIMARY KEY NOT NULL,
    credit_score REAL,
    dbr REAL,
    income_band TEXT,
    FOREIGN KEY (nid) REFERENCES borrower_identity(nid)
);

CREATE TABLE client_behavior (
    cust_id TEXT PRIMARY KEY NOT NULL,
    prior_contracts INTEGER,
    ever_npl INTEGER CHECK (ever_npl IN (0, 1)),
    current_npl INTEGER CHECK (current_npl IN (0, 1)),
    ever_write_off INTEGER CHECK (ever_write_off IN (0, 1)),
    restructuring_spv INTEGER CHECK (restructuring_spv IN (0, 1)),
    risk_segment TEXT,
    FOREIGN KEY (cust_id) REFERENCES borrower_identity(cust_id)
);

CREATE TABLE bureau_score (
    nid TEXT PRIMARY KEY NOT NULL,
    iscore REAL,
    iscore_date TEXT,
    FOREIGN KEY (nid) REFERENCES borrower_identity(nid)
);

CREATE TABLE data_quality_issues (
    issue_id INTEGER PRIMARY KEY AUTOINCREMENT,
    table_name TEXT NOT NULL,
    issue_type TEXT NOT NULL,
    severity TEXT NOT NULL,
    row_count INTEGER NOT NULL,
    details TEXT NOT NULL
);

CREATE INDEX ix_loans_cust_id ON loans(cust_id);
CREATE INDEX ix_loans_nid ON loans(nid);
CREATE INDEX ix_loans_disbursement_date ON loans(disbursement_date);
CREATE INDEX ix_loans_purpose ON loans(loan_purpose);
CREATE INDEX ix_repayment_default ON repayment_status(default_flag);

CREATE VIEW model_dataset AS
SELECT
    l.loan_id,
    l.cust_id,
    l.nid,
    l.loan_amount,
    l.loan_purpose,
    l.interest_rate,
    l.loan_status,
    l.disbursement_date,
    l.vintage,
    l.region,
    l.employment_type,
    l.job_sector,
    l.early_repayment_flag,
    t.loan_term_months,
    t.application_date,
    t.installment_amount,
    t.paid_installments,
    t.outstanding_balance,
    r.days_past_due,
    r.remaining_principal,
    r.default_flag,
    i.credit_score,
    i.dbr,
    i.income_band,
    b.prior_contracts,
    b.ever_npl,
    b.current_npl,
    b.ever_write_off,
    b.restructuring_spv,
    b.risk_segment,
    CASE
        WHEN bs.iscore_date IS NULL OR t.application_date IS NULL THEN NULL
        WHEN date(bs.iscore_date) <= date(t.application_date) THEN bs.iscore
        ELSE NULL
    END AS iscore,
    bs.iscore AS iscore_raw,
    bs.iscore_date
FROM loans l
JOIN repayment_status r ON r.loan_id = l.loan_id
LEFT JOIN contract_terms t ON t.loan_id = l.loan_id
LEFT JOIN client_income i ON i.nid = l.nid
LEFT JOIN client_behavior b ON b.cust_id = l.cust_id
LEFT JOIN bureau_score bs ON bs.nid = l.nid;

