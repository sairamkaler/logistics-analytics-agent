import pytest

from sql_server.errors import ErrorCode, SQLToolError
from sql_server.security.validator import SQLValidator


@pytest.mark.parametrize("sql", ["SELECT 'abc FROM logistics.shipments", "SELECT FROM WHERE (("])
def test_unparseable_sql_is_a_parse_error(sql):
    with pytest.raises(SQLToolError) as exc:
        SQLValidator(("logistics.shipments",)).validate(sql)
    assert exc.value.code is ErrorCode.PARSE_ERROR


_COLUMNS = {"logistics.carriers": {"carrier_id", "carrier_name", "mode"},
            "logistics.shipments": {"shipment_id", "carrier_id", "status"}}


def _column_validator() -> SQLValidator:
    return SQLValidator(tuple(_COLUMNS), columns=_COLUMNS)


def test_column_on_the_wrong_table_names_the_table_that_has_it():
    sql = ("SELECT COUNT(DISTINCT c.carrier_id) FROM logistics.carriers c "
           "JOIN logistics.shipments s ON c.carrier_id = s.carrier_id WHERE s.mode = 'road'")
    with pytest.raises(SQLToolError) as exc:
        _column_validator().validate(sql)
    assert exc.value.code is ErrorCode.INVALID_OBJECT
    assert ("'mode' is not in logistics.shipments (alias s). It is in: logistics.carriers. Use c.mode instead."
            in exc.value.message)


@pytest.mark.parametrize("sql", [
    "SELECT c.mode, s.status FROM logistics.carriers c JOIN logistics.shipments s ON c.carrier_id = s.carrier_id",
    "SELECT carriers.mode FROM logistics.carriers",
    "SELECT mode FROM logistics.shipments",                                       # unqualified: left to the database
    "SELECT x.n FROM (SELECT COUNT(*) AS n FROM logistics.shipments) x",          # subquery alias
    "WITH t AS (SELECT carrier_id AS cid FROM logistics.carriers) SELECT t.cid FROM t",  # CTE alias
    "SELECT c.* FROM logistics.carriers c",
])
def test_columns_the_check_accepts(sql):
    _column_validator().validate(sql)


def test_without_columns_the_check_is_skipped():
    SQLValidator(tuple(_COLUMNS)).validate("SELECT s.mode FROM logistics.shipments s")
