import pytest

from sql_server.errors import ErrorCode, SQLToolError
from sql_server.security.validator import SQLValidator


@pytest.mark.parametrize("sql", ["SELECT 'abc FROM logistics.shipments", "SELECT FROM WHERE (("])
def test_unparseable_sql_is_a_parse_error(sql):
    with pytest.raises(SQLToolError) as exc:
        SQLValidator(("logistics.shipments",)).validate(sql)
    assert exc.value.code is ErrorCode.PARSE_ERROR
