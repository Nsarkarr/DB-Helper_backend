-- Natural Language to SQL demo database (the DATA database)
-- Run as a database owner (e.g. the postgres superuser) against the ttq_demo DB.
-- The service connects as ttq_readonly, which only has SELECT on the allowlisted
-- tables. The internal_notes and api_keys tables must remain invisible.
--
-- Separate the application database when deploying for real:
--   createdb ttq_app
--   # in backend/.env: APP_DATABASE_URL=postgresql://.../ttq_app
-- The service creates ttq_app.users / ttq_app.hidden_columns there on start.
-- Migrate an existing single-DB deployment with scripts/migrate_app_data.sql.
--
-- Two datasets are created:
--   public.*    -- the sales demo (default dataset)
--   matching.*  -- program master/source matching results (program_matching dataset)

DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'ttq_readonly') THEN
        CREATE ROLE ttq_readonly LOGIN PASSWORD 'ttq_readonly';
    END IF;
END
$$;

ALTER ROLE ttq_readonly SET default_transaction_read_only = on;
ALTER ROLE ttq_readonly SET statement_timeout = '10s';

DROP TABLE IF EXISTS api_keys CASCADE;
DROP TABLE IF EXISTS internal_notes CASCADE;
DROP TABLE IF EXISTS order_items CASCADE;
DROP TABLE IF EXISTS orders CASCADE;
DROP TABLE IF EXISTS products CASCADE;
DROP TABLE IF EXISTS employees CASCADE;
DROP TABLE IF EXISTS customers CASCADE;
DROP TABLE IF EXISTS regions CASCADE;

CREATE SCHEMA IF NOT EXISTS matching;
DROP TABLE IF EXISTS matching.match_results CASCADE;
DROP TABLE IF EXISTS matching.master_programs CASCADE;
DROP TABLE IF EXISTS matching.source_programs CASCADE;
DROP TABLE IF EXISTS matching.runs CASCADE;

-- --------------------------------------------------------------------------
-- Allowlisted business schema
-- --------------------------------------------------------------------------
CREATE TABLE regions (
    id integer GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    name text NOT NULL UNIQUE,
    code text NOT NULL UNIQUE
);
COMMENT ON TABLE regions IS 'Sales regions used for reporting.';
COMMENT ON COLUMN regions.name IS 'Human-readable region name.';

CREATE TABLE customers (
    id integer GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    name text NOT NULL,
    email text NOT NULL,
    region_id integer NOT NULL REFERENCES regions(id),
    segment text NOT NULL,
    created_at date NOT NULL
);
COMMENT ON TABLE customers IS 'Customer accounts, one row per customer.';
COMMENT ON COLUMN customers.segment IS 'Commercial segment: SMB, Mid-Market, or Enterprise.';
COMMENT ON COLUMN customers.email IS 'Contact email address.';

CREATE TABLE products (
    id integer GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    name text NOT NULL,
    category text NOT NULL,
    unit_price numeric(10, 2) NOT NULL CHECK (unit_price >= 0),
    active boolean NOT NULL DEFAULT true
);
COMMENT ON TABLE products IS 'Product catalogue with list prices.';
COMMENT ON COLUMN products.unit_price IS 'List price in USD.';

CREATE TABLE orders (
    id integer GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    customer_id integer NOT NULL REFERENCES customers(id),
    order_date date NOT NULL,
    status text NOT NULL,
    channel text NOT NULL,
    total_amount numeric(12, 2) NOT NULL DEFAULT 0,
    discount_pct numeric(5, 2) NOT NULL DEFAULT 0
);
COMMENT ON TABLE orders IS 'Customer orders, one row per order.';
COMMENT ON COLUMN orders.total_amount IS 'Order total in USD after discount.';
COMMENT ON COLUMN orders.discount_pct IS 'Discount percentage applied to the order.';
COMMENT ON COLUMN orders.status IS 'Order lifecycle status.';

CREATE TABLE order_items (
    id integer GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    order_id integer NOT NULL REFERENCES orders(id),
    product_id integer NOT NULL REFERENCES products(id),
    quantity integer NOT NULL CHECK (quantity > 0),
    unit_price numeric(10, 2) NOT NULL,
    line_total numeric(12, 2) NOT NULL
);
COMMENT ON TABLE order_items IS 'Individual line items belonging to an order.';

CREATE TABLE employees (
    id integer GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    name text NOT NULL,
    role text NOT NULL,
    region_id integer NOT NULL REFERENCES regions(id),
    salary numeric(12, 2) NOT NULL,
    ssn text NOT NULL,
    hired_at date NOT NULL
);
COMMENT ON TABLE employees IS 'Internal staff directory. Salary and SSN are sensitive.';
COMMENT ON COLUMN employees.salary IS 'Annual salary in USD. Sensitive.';
COMMENT ON COLUMN employees.ssn IS 'Social security number. Sensitive.';

-- --------------------------------------------------------------------------
-- Non-allowlisted tables (must never be visible to the LLM or clients)
-- --------------------------------------------------------------------------
CREATE TABLE internal_notes (
    id integer GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    note text NOT NULL
);
COMMENT ON TABLE internal_notes IS 'Internal-only notes; not allowlisted.';

CREATE TABLE api_keys (
    id integer GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    key_hash text NOT NULL,
    owner text NOT NULL
);
COMMENT ON TABLE api_keys IS 'Service credentials; not allowlisted.';

-- --------------------------------------------------------------------------
-- Demo data
-- --------------------------------------------------------------------------
SELECT setseed(0.42);

INSERT INTO regions (name, code) VALUES
    ('North', 'N'),
    ('South', 'S'),
    ('East', 'E'),
    ('West', 'W');

INSERT INTO customers (name, email, region_id, segment, created_at)
SELECT
    'Customer ' || lpad(i::text, 2, '0'),
    'customer' || i || '@example.com',
    ((i - 1) % 4) + 1,
    (ARRAY['SMB', 'SMB', 'Mid-Market', 'Enterprise'])[((i - 1) % 4) + 1],
    CURRENT_DATE - ((i * 13) % 700)
FROM generate_series(1, 40) AS s(i);

INSERT INTO products (name, category, unit_price, active) VALUES
    ('Desk Lamp', 'Lighting', 49.00, true),
    ('Office Chair', 'Furniture', 249.00, true),
    ('Standing Desk', 'Furniture', 599.00, true),
    ('Monitor 27"', 'Electronics', 329.00, true),
    ('Mechanical Keyboard', 'Electronics', 119.00, true),
    ('Wireless Mouse', 'Electronics', 39.00, true),
    ('Notebook Set', 'Stationery', 12.50, true),
    ('Pen Pack', 'Stationery', 8.00, true),
    ('Coffee Maker', 'Kitchen', 89.00, true),
    ('Water Bottle', 'Kitchen', 24.00, true),
    ('Headphones', 'Electronics', 149.00, true),
    ('Webcam', 'Electronics', 79.00, true);

INSERT INTO orders (customer_id, order_date, status, channel, total_amount, discount_pct)
SELECT
    (floor(random() * 40) + 1)::int,
    CURRENT_DATE - (floor(random() * 540))::int,
    (ARRAY['completed', 'completed', 'completed', 'completed', 'pending', 'cancelled'])[(floor(random() * 6) + 1)::int],
    (ARRAY['online', 'online', 'store', 'partner'])[(floor(random() * 4) + 1)::int],
    0,
    (ARRAY[0, 0, 0, 0, 5, 10, 15])[(floor(random() * 7) + 1)::int]
FROM generate_series(1, 420) AS s(i);

INSERT INTO order_items (order_id, product_id, quantity, unit_price, line_total)
SELECT
    o.id,
    p.id,
    item.quantity,
    p.unit_price,
    item.quantity * p.unit_price
FROM orders o
CROSS JOIN LATERAL (
    SELECT
        (floor(random() * 12) + 1)::int AS product_id,
        (floor(random() * 3) + 1)::int AS quantity
    FROM generate_series(1, 1 + ((o.id * 7) % 3))
) AS item
JOIN products p ON p.id = item.product_id;

-- Keep order totals consistent with their line items.
UPDATE orders o
SET total_amount = ROUND(items.total * (1 - o.discount_pct / 100.0), 2)
FROM (SELECT order_id, SUM(line_total) AS total FROM order_items GROUP BY order_id) AS items
WHERE o.id = items.order_id;

INSERT INTO employees (name, role, region_id, salary, ssn, hired_at)
SELECT
    'Employee ' || lpad(i::text, 2, '0'),
    (ARRAY['Account Executive', 'Sales Manager', 'Support Specialist', 'Analyst'])[((i - 1) % 4) + 1],
    ((i - 1) % 4) + 1,
    ROUND((65000 + random() * 70000)::numeric, 2),
    lpad((100 + i)::text, 3, '0') || '-' || lpad((20 + i)::text, 2, '0') || '-' || lpad((1000 + i)::text, 4, '0'),
    CURRENT_DATE - ((i * 97) % 2000)
FROM generate_series(1, 12) AS s(i);

INSERT INTO internal_notes (note) VALUES
    ('Do not expose the internal notes table.'),
    ('Quarterly review scheduled for next month.'),
    ('Contact the data team before changing the schema.');

INSERT INTO api_keys (key_hash, owner) VALUES
    ('not-a-real-hash-1', 'billing-service'),
    ('not-a-real-hash-2', 'analytics-service'),
    ('not-a-real-hash-3', 'support-tool');

CREATE INDEX idx_orders_order_date ON orders (order_date);
CREATE INDEX idx_orders_customer_id ON orders (customer_id);
CREATE INDEX idx_order_items_order_id ON order_items (order_id);
CREATE INDEX idx_customers_region_id ON customers (region_id);

-- --------------------------------------------------------------------------
-- Program matching dataset
-- Mirrors an Excel matching application: one run compares a master program
-- inventory against a source program inventory and stores a percentage per
-- candidate pair. Unmatched sources have a null master_program_id.
-- --------------------------------------------------------------------------
CREATE TABLE matching.runs (
    run_id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    run_code text NOT NULL UNIQUE,
    started_at timestamptz NOT NULL,
    completed_at timestamptz,
    master_file text NOT NULL,
    source_file text NOT NULL,
    status text NOT NULL CHECK (status IN ('completed', 'running', 'failed')),
    is_current boolean NOT NULL DEFAULT false,
    notes text
);
COMMENT ON TABLE matching.runs IS 'One row per Excel matching run (master file + source file).';
COMMENT ON COLUMN matching.runs.run_code IS 'Stable run code such as 2026-11-refresh.';
COMMENT ON COLUMN matching.runs.is_current IS 'True for the latest completed run. Filter on this for current results.';
COMMENT ON COLUMN matching.runs.master_file IS 'Master Excel file name.';
COMMENT ON COLUMN matching.runs.source_file IS 'Source Excel file name.';

CREATE UNIQUE INDEX idx_matching_one_current_run
    ON matching.runs (is_current) WHERE is_current;

CREATE TABLE matching.master_programs (
    run_id bigint NOT NULL REFERENCES matching.runs(run_id) ON DELETE CASCADE,
    program_id text NOT NULL,
    program_name text NOT NULL,
    program_title text NOT NULL,
    program_type text NOT NULL,
    language text NOT NULL,
    PRIMARY KEY (run_id, program_id)
);
COMMENT ON TABLE matching.master_programs IS 'Programs from the master Excel file, one row per program per run.';
COMMENT ON COLUMN matching.master_programs.program_id IS 'Program identifier from the master file.';
COMMENT ON COLUMN matching.master_programs.program_name IS 'Short program name or code.';
COMMENT ON COLUMN matching.master_programs.program_title IS 'Human-readable program title.';
COMMENT ON COLUMN matching.master_programs.program_type IS 'Program type such as Batch or Online.';
COMMENT ON COLUMN matching.master_programs.language IS 'Implementation language such as COBOL, RPG, Java, or JCL.';

CREATE TABLE matching.source_programs (
    run_id bigint NOT NULL REFERENCES matching.runs(run_id) ON DELETE CASCADE,
    program_id text NOT NULL,
    program_name text NOT NULL,
    program_title text NOT NULL,
    program_type text NOT NULL,
    language text NOT NULL,
    PRIMARY KEY (run_id, program_id)
);
COMMENT ON TABLE matching.source_programs IS 'Programs from the source Excel file, one row per program per run.';
COMMENT ON COLUMN matching.source_programs.program_id IS 'Program identifier from the source file.';
COMMENT ON COLUMN matching.source_programs.program_name IS 'Short program name or code.';
COMMENT ON COLUMN matching.source_programs.program_title IS 'Human-readable program title.';

CREATE TABLE matching.match_results (
    match_id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    run_id bigint NOT NULL REFERENCES matching.runs(run_id) ON DELETE CASCADE,
    master_program_id text,
    source_program_id text NOT NULL,
    match_percentage numeric(5, 2) CHECK (match_percentage BETWEEN 0 AND 100),
    match_status text NOT NULL CHECK (match_status IN ('matched', 'review', 'unmatched')),
    match_method text NOT NULL,
    reviewed boolean NOT NULL DEFAULT false,
    FOREIGN KEY (run_id, master_program_id)
        REFERENCES matching.master_programs (run_id, program_id),
    FOREIGN KEY (run_id, source_program_id)
        REFERENCES matching.source_programs (run_id, program_id)
);
COMMENT ON TABLE matching.match_results IS 'Candidate master/source program pairs with similarity scores.';
COMMENT ON COLUMN matching.match_results.master_program_id IS 'Matched master program; null when the source program has no match.';
COMMENT ON COLUMN matching.match_results.source_program_id IS 'Source program being matched.';
COMMENT ON COLUMN matching.match_results.match_percentage IS 'Similarity score from 0 to 100; higher is closer. Null when unmatched.';
COMMENT ON COLUMN matching.match_results.match_status IS 'matched (>=95), review (80-94.99), or unmatched (no candidate).';
COMMENT ON COLUMN matching.match_results.match_method IS 'Matching algorithm or manual review.';
COMMENT ON COLUMN matching.match_results.reviewed IS 'Whether a human reviewed this pair.';

CREATE INDEX idx_match_results_run ON matching.match_results (run_id);
CREATE INDEX idx_match_results_master ON matching.match_results (run_id, master_program_id);
CREATE INDEX idx_match_results_source ON matching.match_results (run_id, source_program_id);
CREATE INDEX idx_match_results_percentage ON matching.match_results (match_percentage);
CREATE INDEX idx_master_programs_run ON matching.master_programs (run_id);
CREATE INDEX idx_source_programs_run ON matching.source_programs (run_id);

INSERT INTO matching.runs
    (run_code, started_at, completed_at, master_file, source_file, status, is_current, notes)
VALUES
    (
        '2026-11-refresh',
        '2026-11-02 10:30:00+00',
        '2026-11-02 10:52:00+00',
        'master_programs_2026-11.xlsx',
        'source_programs_2026-11.xlsx',
        'completed',
        true,
        'Monthly refresh of the program inventory.'
    );

INSERT INTO matching.master_programs
    (run_id, program_id, program_name, program_title, program_type, language)
SELECT
    r.run_id,
    v.program_id,
    v.program_name,
    v.program_title,
    v.program_type,
    v.language
FROM matching.runs r
CROSS JOIN (VALUES
    ('ACCTUPD',  'ACCTUPD',  'Accounts Receivable Update',       'Batch',  'COBOL'),
    ('CUSTMAST', 'CUSTMAST', 'Customer Master Maintenance',      'Online', 'COBOL'),
    ('INVGEN',   'INVGEN',   'Invoice Generation',               'Batch',  'COBOL'),
    ('PAYROLL',  'PAYROLL',  'Payroll Calculation',              'Batch',  'COBOL'),
    ('RPTMONTH', 'RPTMONTH', 'Monthly Sales Report',             'Batch',  'RPG'),
    ('ORDENTRY', 'ORDENTRY', 'Order Entry',                      'Online', 'COBOL'),
    ('STOCKUPD', 'STOCKUPD', 'Inventory Stock Update',           'Batch',  'COBOL'),
    ('GLPOST',   'GLPOST',   'General Ledger Posting',           'Batch',  'PL/I'),
    ('TAXCALC',  'TAXCALC',  'Tax Calculation',                  'Online', 'COBOL'),
    ('SHIPTRK',  'SHIPTRK',  'Shipment Tracking',                'Online', 'Java'),
    ('CUSTINQ',  'CUSTINQ',  'Customer Inquiry',                 'Online', 'CICS'),
    ('ENDPROC',  'ENDPROC',  'Month-End Processing',             'Batch',  'JCL'),
    ('LEGACY01', 'LEGACY01', 'Legacy Billing Extract',           'Batch',  'COBOL')
) AS v(program_id, program_name, program_title, program_type, language)
WHERE r.run_code = '2026-11-refresh';

INSERT INTO matching.source_programs
    (run_id, program_id, program_name, program_title, program_type, language)
SELECT
    r.run_id,
    v.program_id,
    v.program_name,
    v.program_title,
    v.program_type,
    v.language
FROM matching.runs r
CROSS JOIN (VALUES
    ('ACCTUPD2',  'ACCTUPD2',  'Accounts Receivable Update - Version 2', 'Batch',  'COBOL'),
    ('ACCTUPD3',  'ACCTUPD3',  'Accounts Receivable Update - Batch',     'Batch',  'COBOL'),
    ('CUSTMNT',   'CUSTMNT',   'Customer Master Maintenance (New)',      'Online', 'COBOL'),
    ('INVOICEG',  'INVOICEG',  'Invoice Generation Program',             'Batch',  'COBOL'),
    ('PAYROLLC',  'PAYROLLC',  'Payroll Calculation Copy',               'Batch',  'COBOL'),
    ('RPTMONTH',  'RPTMONTH',  'Monthly Sales Report',                   'Batch',  'RPG'),
    ('ORDERENT',  'ORDERENT',  'Order Entry Screen',                     'Online', 'COBOL'),
    ('STOCKUPD',  'STOCKUPD',  'Inventory Stock Update',                 'Batch',  'COBOL'),
    ('GLPOST1',   'GLPOST1',   'General Ledger Posting',                 'Batch',  'PL/I'),
    ('TAXCALC',   'TAXCALC',   'Tax Calculation',                        'Online', 'COBOL'),
    ('SHIPTRACK', 'SHIPTRACK', 'Shipment Tracking',                      'Online', 'Java'),
    ('CUSTINQ',   'CUSTINQ',   'Customer Inquiry',                       'Online', 'CICS'),
    ('ENDPROC',   'ENDPROC',   'Month-End Processing',                   'Batch',  'JCL'),
    ('UNKNOWN1',  'UNKNOWN1',  'Legacy Utilities',                       'Batch',  'COBOL'),
    ('WEBSVC1',   'WEBSVC1',   'Web Service Gateway',                    'Online', 'Java')
) AS v(program_id, program_name, program_title, program_type, language)
WHERE r.run_code = '2026-11-refresh';

INSERT INTO matching.match_results
    (run_id, master_program_id, source_program_id, match_percentage, match_status, match_method, reviewed)
SELECT
    r.run_id,
    v.master_program_id,
    v.source_program_id,
    v.match_percentage,
    v.match_status,
    v.match_method,
    v.reviewed
FROM matching.runs r
CROSS JOIN (VALUES
    ('ACCTUPD',  'ACCTUPD2',  96.50, 'matched', 'fuzzy_name_title',  true),
    ('ACCTUPD',  'ACCTUPD3',  89.00, 'review',  'token_similarity',  false),
    ('CUSTMAST', 'CUSTMNT',   93.00, 'review',  'fuzzy_name_title',  false),
    ('INVGEN',   'INVOICEG',  97.00, 'matched', 'exact_name',        true),
    ('PAYROLL',  'PAYROLLC',  98.60, 'matched', 'exact_name',        true),
    ('RPTMONTH', 'RPTMONTH', 100.00, 'matched', 'exact_name',        true),
    ('ORDENTRY', 'ORDERENT',  93.20, 'review',  'fuzzy_name_title',  false),
    ('STOCKUPD', 'STOCKUPD',  97.80, 'matched', 'exact_name',        true),
    ('GLPOST',   'GLPOST1',   94.00, 'review',  'fuzzy_name_title',  false),
    ('TAXCALC',  'TAXCALC',  100.00, 'matched', 'exact_name',        true),
    ('SHIPTRK',  'SHIPTRACK', 96.00, 'matched', 'fuzzy_name_title',  false),
    ('CUSTINQ',  'CUSTINQ',  100.00, 'matched', 'exact_name',        true),
    ('ENDPROC',  'ENDPROC',   99.40, 'matched', 'exact_name',        true),
    (NULL,       'UNKNOWN1',   NULL, 'unmatched', 'no_candidate',     false),
    (NULL,       'WEBSVC1',    NULL, 'unmatched', 'no_candidate',     false)
) AS v(master_program_id, source_program_id, match_percentage, match_status, match_method, reviewed)
WHERE r.run_code = '2026-11-refresh';

-- --------------------------------------------------------------------------
-- Read-only role: SELECT on allowlisted tables only.
-- No grants on internal_notes or api_keys.
-- --------------------------------------------------------------------------
DO $$
BEGIN
    EXECUTE format('GRANT CONNECT ON DATABASE %I TO ttq_readonly', current_database());
END
$$;
GRANT USAGE ON SCHEMA public TO ttq_readonly;
GRANT SELECT ON regions, customers, products, orders, order_items, employees TO ttq_readonly;
REVOKE ALL ON internal_notes, api_keys FROM ttq_readonly;

GRANT USAGE ON SCHEMA matching TO ttq_readonly;
GRANT SELECT ON matching.runs, matching.master_programs,
                matching.source_programs, matching.match_results
    TO ttq_readonly;

ANALYZE regions;
ANALYZE customers;
ANALYZE products;
ANALYZE orders;
ANALYZE order_items;
ANALYZE employees;
ANALYZE matching.runs;
ANALYZE matching.master_programs;
ANALYZE matching.source_programs;
ANALYZE matching.match_results;
