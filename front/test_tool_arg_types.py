import json

from front.frontend import parse_tool_call, typed_value, _declared_types

SCHEMA = {"parameters": {"properties": {"flag": {"type": "boolean"}, "n": {"type": "integer"}, "tags": {"type": "array"},
                                        "opts": {"type": "object"}, "note": {"type": "string"}}}}


def call(params: str):
    return parse_tool_call(f"<function=f>\n{params}</function>", SCHEMA).arguments


def test_python_booleans_become_booleans():
    assert call("<parameter=flag>\nTrue\n</parameter>\n") == {"flag": True}
    assert call("<parameter=flag>\nfalse\n</parameter>\n") == {"flag": False}


def test_python_literals():
    assert call("<parameter=tags>\n['a', 'b']\n</parameter>\n") == {"tags": ["a", "b"]}
    assert call("<parameter=opts>\n{'k': 1, 'on': True}\n</parameter>\n") == {"opts": {"k": 1, "on": True}}
    assert call("<parameter=n>\nNone\n</parameter>\n") == {"n": None}


def test_strings_stay_strings():
    assert call("<parameter=note>\nTrue\n</parameter>\n") == {"note": "True"}
    assert call("<parameter=note>\n[not a list\n</parameter>\n") == {"note": "[not a list"}
    assert typed_value("hello", None) == "hello"


def test_json_unchanged():
    assert call("<parameter=n>\n42\n</parameter>\n") == {"n": 42}
    assert call("<parameter=tags>\n[\"x\"]\n</parameter>\n") == {"tags": ["x"]}


def test_unserializable_literals_fall_back_to_text():
    # A set: valid Python, but json.dumps has no representation for it.
    assert call("<parameter=tags>\n{'a', 'b'}\n</parameter>\n") == {"tags": "{'a', 'b'}"}
    # A list holding bytes: ast.literal_eval accepts it, json.dumps does not.
    assert call("<parameter=tags>\n[b'x']\n</parameter>\n") == {"tags": "[b'x']"}
    # A set containing a dict: ast.literal_eval itself raises TypeError (unhashable dict), not caught before.
    assert call("<parameter=opts>\n{{'a': 1}}\n</parameter>\n") == {"opts": "{{'a': 1}}"}
    # A dict keyed by a list: ast.literal_eval raises TypeError (unhashable list key).
    assert call("<parameter=opts>\n{[1]: 2}\n</parameter>\n") == {"opts": "{[1]: 2}"}
    # json.loads happily parses this to inf; json.dumps would then write invalid JSON ("Infinity").
    assert call("<parameter=n>\n1e999\n</parameter>\n") == {"n": "1e999"}
    # Ellipsis: ast.literal_eval accepts it inside a list, json.dumps has no representation for it.
    assert call("<parameter=tags>\n[...]\n</parameter>\n") == {"tags": "[...]"}


def test_deeply_nested_text_falls_back_to_text():
    # json.loads raises RecursionError (not ValueError) past Python's own recursion limit; ast.literal_eval
    # raises SyntaxError on the same text (too many nested brackets), already caught. Neither should crash.
    deep = "[" * 100_000
    assert call(f"<parameter=tags>\n{deep}\n</parameter>\n") == {"tags": deep}


def test_schema_cases():
    # A pure string type (declared as a one-item list) is never converted.
    assert typed_value("None", ["string"]) == "None"
    assert typed_value("True", "string") == "True"
    # ["string", "null"]: None may become null because the schema also names that other type.
    assert typed_value("None", ["string", "null"]) is None
    # ["string", "array"]: a real Python-literal list converts because the schema also names "array".
    assert typed_value("['a']", ["string", "array"]) == ["a"]
    # Same declared types, but plain text that isn't a Python/JSON literal stays a string.
    assert typed_value("hello world", ["string", "array"]) == "hello world"
    # The bug this review caught: ["string", "null"] names nothing boolean or array-shaped, so a Python
    # reading of either type must stay text, not quietly become a bool or a list.
    assert typed_value("True", ["string", "null"]) == "True"
    assert typed_value("['a']", ["string", "null"]) == "['a']"


def test_anyof_schema_without_a_plain_type_restricts_conversion():
    """The review's actual failing case: a real tool schema using anyOf/oneOf instead of a plain "type" (so
    (props.get(pname) or {}).get("type") alone would read None, not a list) must still restrict Python-style
    readings to the types the schema names — tested through parse_tool_call, not typed_value directly."""
    schema = {"parameters": {"properties": {
        "note": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        "tags": {"anyOf": [{"type": "string"}, {"type": "array"}]},
        "opt": {"oneOf": [{"type": "string"}, {"type": "boolean"}]},
    }}}

    def call_anyof(params: str):
        return parse_tool_call(f"<function=f>\n{params}</function>", schema).arguments

    assert _declared_types(schema["parameters"]["properties"]["note"]) == ["string", "null"]
    assert _declared_types(schema["parameters"]["properties"]["opt"]) == ["string", "boolean"]
    # anyOf [string, null]: True is neither -> stays text, not a bool.
    assert call_anyof("<parameter=note>\nTrue\n</parameter>\n") == {"note": "True"}
    # anyOf [string, null]: None is declared (as "null") -> becomes None.
    assert call_anyof("<parameter=note>\nNone\n</parameter>\n") == {"note": None}
    # anyOf [string, array]: a real list is declared (as "array") -> converts.
    assert call_anyof("<parameter=tags>\n['a', 'b']\n</parameter>\n") == {"tags": ["a", "b"]}
    # anyOf [string, array]: True is neither -> stays text.
    assert call_anyof("<parameter=tags>\nTrue\n</parameter>\n") == {"tags": "True"}
    # oneOf [string, boolean]: True is declared -> converts.
    assert call_anyof("<parameter=opt>\nTrue\n</parameter>\n") == {"opt": True}
    # oneOf [string, boolean]: a list is not declared -> stays text.
    assert call_anyof("<parameter=opt>\n['a']\n</parameter>\n") == {"opt": "['a']"}


def streamed(params: str, schema=None):
    """The arguments a streaming client assembles from tool_args pieces (the server's stream_tools path)."""
    from front.frontend import OutputParser
    schema = schema if schema is not None else SCHEMA
    p = OutputParser(thinking=False, tools=[{"name": "f", **schema}], stream_tools=True)
    text = f"<tool_call>\n<function=f>\n{params}</function>\n</tool_call>"
    evs = [e for i in range(0, len(text), 7) for e in p.feed(text[i:i + 7])]
    evs += p.finish() if hasattr(p, "finish") else []
    return json.loads("".join(e.text for e in evs if e.kind == "tool_args"))


def test_streamed_python_values_become_typed():
    assert streamed("<parameter=flag>\nTrue\n</parameter>\n<parameter=note>\nFalse\n</parameter>\n") == {"flag": True, "note": "False"}
    assert streamed("<parameter=tags>\n['a', 'b']\n</parameter>\n<parameter=n>\n3\n</parameter>\n") == {"tags": ["a", "b"], "n": 3}


def test_streamed_unserializable_literals_fall_back_to_text():
    assert streamed("<parameter=tags>\n{'a', 'b'}\n</parameter>\n") == {"tags": "{'a', 'b'}"}
    assert streamed("<parameter=tags>\n[b'x']\n</parameter>\n") == {"tags": "[b'x']"}
    assert streamed("<parameter=opts>\n{{'a': 1}}\n</parameter>\n") == {"opts": "{{'a': 1}}"}
    assert streamed("<parameter=opts>\n{[1]: 2}\n</parameter>\n") == {"opts": "{[1]: 2}"}
    assert streamed("<parameter=n>\n1e999\n</parameter>\n") == {"n": "1e999"}
    assert streamed("<parameter=tags>\n[...]\n</parameter>\n") == {"tags": "[...]"}


def test_streamed_deeply_nested_text_falls_back_to_text():
    deep = "[" * 100_000
    assert streamed(f"<parameter=tags>\n{deep}\n</parameter>\n") == {"tags": deep}


def test_streamed_anyof_schema_without_a_plain_type_restricts_conversion():
    schema = {"parameters": {"properties": {
        "note": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        "tags": {"anyOf": [{"type": "string"}, {"type": "array"}]},
    }}}
    assert streamed("<parameter=note>\nTrue\n</parameter>\n", schema=schema) == {"note": "True"}
    assert streamed("<parameter=note>\nNone\n</parameter>\n", schema=schema) == {"note": None}
    assert streamed("<parameter=tags>\n['a', 'b']\n</parameter>\n", schema=schema) == {"tags": ["a", "b"]}
    assert streamed("<parameter=tags>\nTrue\n</parameter>\n", schema=schema) == {"tags": "True"}
