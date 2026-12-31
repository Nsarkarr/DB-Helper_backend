-- ==========================================================================
-- Move Querywise application data (users + hidden-column restrictions) from
-- ttq_app INSIDE the data database to the standalone application database.
--
-- Run ONCE after setting APP_DATABASE_URL in backend/.env, e.g.:
--   psql "$APP_DATABASE_URL" -v host=localhost -v old_db=smart_city -f migrate_app_data.sql
-- or edit the two \set / \connect lines below for your servers.
--
-- The copies here are transactional and ON CONFLICT DO NOTHING, so running
-- the script twice is harmless. DROP the old tables only after verifying
-- login works against the new application database.
-- ==========================================================================

\set ON_ERROR_STOP on
\connect :old_db :host

-- Export the old ttq_app tables into temp tables on THIS connection.
CREATE TEMP TABLE _old_users AS SELECT * FROM ttq_app.users;
CREATE TEMP TABLE _old_hidden AS SELECT * FROM ttq_app.hidden_columns;

\connect db_helper :host

CREATE SCHEMA IF NOT EXISTS ttq_app;
CREATE TABLE IF NOT EXISTS ttq_app.users (
    id         BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    username   TEXT UNIQUE NOT NULL,
    password_hash TEXT NOT NULL,
    role       TEXT NOT NULL DEFAULT 'user' CHECK (role IN ('admin', 'user')),
    is_active  BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS ttq_app.hidden_columns (
    dataset     TEXT NOT NULL,
    table_name  TEXT NOT NULL,
    column_name TEXT NOT NULL,
    PRIMARY KEY (dataset, table_name, column_name)
);

BEGIN;
INSERT INTO ttq_app.users (username, password_hash, role, is_active, created_at, updated_at)
SELECT username, password_hash, role, is_active, created_at, updated_at
FROM _old_users
ON CONFLICT (username) DO NOTHING;

INSERT INTO ttq_app.hidden_columns (dataset, table_name, column_name)
SELECT dataset, table_name, column_name
FROM _old_hidden
ON CONFLICT (dataset, table_name, column_name) DO NOTHING;
COMMIT;

SELECT 'users copied: ' || count(*)::text FROM ttq_app.users;
SELECT 'hidden columns copied: ' || count(*)::text FROM ttq_app.hidden_columns;

-- After verifying login against the new app DB, drop the old copies in the
-- data database (uncomment):
-- \connect smart_city :host
-- DROP SCHEMA ttq_app CASCADE;
