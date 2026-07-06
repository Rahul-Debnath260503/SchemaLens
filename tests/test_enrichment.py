from db_introspection.enrichment import enrich_objects, infer_textual_dependencies
from db_introspection.models import DatabaseObject


def object_record(object_type: str, name: str, ddl: str = "") -> DatabaseObject:
    return DatabaseObject(
        object_type=object_type,
        schema_name="dss",
        object_name=name,
        identity=name,
        source_database="postgresql:default:app",
        ddl=ddl,
        raw={"columns": []} if object_type == "table" else {},
    )


def test_qualified_textual_dependency_is_labeled_as_inference() -> None:
    table = object_record("table", "rainfall")
    function = object_record(
        "function",
        "refresh_output",
        "CREATE FUNCTION dss.refresh_output() RETURNS void AS $$ "
        "UPDATE dss.rainfall SET updated = true; $$ LANGUAGE sql;",
    )

    edges = infer_textual_dependencies([table, function], [])

    assert len(edges) == 1
    assert edges[0].source_id == function.object_id
    assert edges[0].target_id == table.object_id
    assert edges[0].discovered_via == "definition_text"
    assert edges[0].confidence == "medium"


def test_enrichment_populates_search_and_related_objects() -> None:
    table = object_record("table", "groundwater_measurement")
    table.raw["columns"] = [
        {
            "column_name": "water_level",
            "data_type": "numeric",
            "description": "Observed groundwater depth",
        }
    ]

    enrich_objects([table], [])

    assert "water_level" in table.enrichment["search_text"]
    assert "groundwater" in table.enrichment["business_tags"]
    assert table.enrichment["inference"]["is_inferred"] is True

