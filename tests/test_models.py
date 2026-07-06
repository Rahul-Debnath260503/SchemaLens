from datetime import datetime, timezone
from decimal import Decimal

from db_introspection.models import DatabaseObject, json_safe


def test_overloaded_routines_have_unique_ids_and_file_stems() -> None:
    first = DatabaseObject(
        object_type="function",
        schema_name="public",
        object_name="calculate",
        identity="calculate(integer)",
        source_database="postgresql:default:app",
    )
    second = DatabaseObject(
        object_type="function",
        schema_name="public",
        object_name="calculate",
        identity="calculate(text)",
        source_database="postgresql:default:app",
    )

    assert first.object_id != second.object_id
    assert first.file_stem != second.file_stem


def test_json_safe_preserves_non_json_database_values() -> None:
    value = {
        "amount": Decimal("10.50"),
        "created": datetime(2026, 1, 2, tzinfo=timezone.utc),
        "payload": b"abc",
    }

    result = json_safe(value)

    assert result["amount"] == "10.50"
    assert result["created"].startswith("2026-01-02")
    assert result["payload"] == "\\x616263"

