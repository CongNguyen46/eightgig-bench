import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("build_testset", Path(__file__).parents[1] / "tools/build_testset.py")


def build():
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_parameter_named_type_survives_conversion():
    schema = {"type": "dict", "properties": {"type": {"type": "string"}, "n": {"type": "float"}, "x": {"type": "any"}}}
    assert build().openai_schema(schema) == {
        "type": "object",
        "properties": {"type": {"type": "string"}, "n": {"type": "number"}, "x": {}},
    }


def test_tuple_becomes_array_and_nested_types_convert():
    schema = {"type": "array", "items": {"type": "tuple", "items": {"type": "dict"}}}
    assert build().openai_schema(schema) == {
        "type": "array",
        "items": {"type": "array", "items": {"type": "object"}},
    }


def test_dots_leave_function_names():
    tool = build().openai_tool({"name": "a.b.c", "description": "d", "parameters": {"type": "dict", "properties": {}}})
    assert tool["function"]["name"] == "a_b_c"
