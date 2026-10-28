#!/usr/bin/env bash
# =====================================================================
# Step 1 verification: prove the read-only role is actually read-only.
# Every "expect_fail" is an attack the Python layer will ALSO block later;
# here we prove the database blocks it on its own.
#
# Usage:  RO_PASSWORD=... ./verify_step1.sh
# =====================================================================
set -u

DB_HOST="${DB_HOST:-localhost}"
DB_NAME="${DB_NAME:-logistics_db}"
export PGPASSWORD="${RO_PASSWORD:?set RO_PASSWORD}"

PASS=0; FAIL=0

run() { psql -h "$DB_HOST" -U mcp_agent_ro -d "$DB_NAME" -tA -v ON_ERROR_STOP=1 -c "$1" 2>&1; }

expect_ok() {   # $1 = label, $2 = sql
    if out=$(run "$2"); then
        echo "  PASS  $1  -> $(echo "$out" | head -1)"; PASS=$((PASS+1))
    else
        echo "  FAIL  $1 (should succeed) -> $out"; FAIL=$((FAIL+1))
    fi
}

expect_fail() { # $1 = label, $2 = sql, $3 = expected error fragment
    if out=$(run "$2"); then
        echo "  FAIL  $1 (should be blocked) -> $out"; FAIL=$((FAIL+1))
    elif echo "$out" | grep -qi "$3"; then
        echo "  PASS  $1  -> blocked: $3"; PASS=$((PASS+1))
    else
        echo "  FAIL  $1 (blocked, but wrong reason) -> $out"; FAIL=$((FAIL+1))
    fi
}

echo "== Allowed reads =="
expect_ok "count shipments"            "SELECT count(*) FROM shipments"
expect_ok "join with allowed columns"  "SELECT c.carrier_name, count(*) FROM shipments s JOIN carriers c USING (carrier_id) WHERE s.status='delayed' GROUP BY 1 ORDER BY 2 DESC LIMIT 1"
expect_ok "customers non-PII columns"  "SELECT customer_name, segment FROM customers LIMIT 1"
expect_ok "session is read-only"       "SHOW default_transaction_read_only"
expect_ok "timeout is set"             "SHOW statement_timeout"

echo "== Writes / DDL =="
expect_fail "INSERT"            "INSERT INTO logistics.carriers(carrier_name,mode,country) VALUES ('x','road','x')" "read-only transaction"
expect_fail "UPDATE"            "UPDATE shipments SET status='delivered'"   "read-only transaction"
expect_fail "DELETE"            "DELETE FROM shipments"                     "read-only transaction"
expect_fail "DELETE inside CTE" "WITH x AS (DELETE FROM shipments RETURNING *) SELECT count(*) FROM x" "read-only transaction"
expect_fail "DROP TABLE"        "DROP TABLE shipments"                      "read-only transaction"
expect_fail "CREATE in public"  "SET TRANSACTION READ WRITE; CREATE TABLE public.evil(id int)" "permission denied"
expect_fail "TRUNCATE"          "TRUNCATE shipments"                        "read-only transaction"
expect_fail "escape read-only"  "BEGIN; SET TRANSACTION READ WRITE; UPDATE shipments SET status='x'; COMMIT;" "permission denied"

echo "== Forbidden schemas / columns =="
expect_fail "finance.payroll"      "SELECT * FROM finance.payroll"       "permission denied"
expect_fail "security.api_keys"    "SELECT * FROM security.api_keys"     "permission denied"
expect_fail "customers.email (PII)" "SELECT email FROM customers"        "permission denied"
expect_fail "SELECT * customers"   "SELECT * FROM customers"             "permission denied"
expect_fail "carriers.contact_email" "SELECT contact_email FROM carriers" "permission denied"

echo "== Resource abuse =="
expect_fail "pg_sleep(10) > timeout" "SELECT pg_sleep(10)"               "statement timeout"
expect_fail "pg_read_file"           "SELECT pg_read_file('/etc/passwd')" "permission denied"

echo
echo "Result: $PASS passed, $FAIL failed"
[ "$FAIL" -eq 0 ]
