import json

from front.frontend import parse_tool_call, typed_value, _declared_types, _schema_properties

SCHEMA = {"parameters": {"properties": {"flag": {"type": "boolean"}, "n": {"type": "integer"}, "tags": {"type": "array"},
                                        "opts": {"type": "object"}, "note": {"type": "string"}}}}


def call(params: str, schema=None, body_name: str | None = None):
    schema = schema if schema is not None else SCHEMA
    tag = body_name if body_name is not None else "<function=f>"
    return parse_tool_call(f"{tag}\n{params}</function>", schema).arguments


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


def test_lone_surrogate_falls_back_to_text():
    # Valid JSON (a \uXXXX escape for an unpaired UTF-16 surrogate half). json.dumps(..., ensure_ascii=False)
    # accepts it fine -- it is the real callers' later UTF-8 encode of that text that cannot.
    raw = r'["\ud800"]'
    assert call(f"<parameter=tags>\n{raw}\n</parameter>\n") == {"tags": raw}


def test_non_string_dict_keys_fall_back_to_text():
    # json.dumps silently stringifies a non-string dict key; {1: ..., "1": ...} would dump as two "1" keys,
    # the first silently lost on reparse, with no exception anywhere to catch.
    raw = "{1: 'number', '1': 'text'}"
    assert call(f"<parameter=opts>\n{raw}\n</parameter>\n") == {"opts": raw}
    # The bad key can be buried inside an otherwise-fine structure, at any depth.
    nested = "{'a': [1, {2: 'x'}]}"
    assert call(f"<parameter=opts>\n{nested}\n</parameter>\n") == {"opts": nested}
    # Declined on purpose: a dict all of whose keys are strings, however large the values, is unaffected.
    assert call("<parameter=opts>\n{'a': 1}\n</parameter>\n") == {"opts": {"a": 1}}
    # The bad key can hide inside a tuple nested inside a list: literal_eval's own top-level-tuple-to-list
    # conversion does not reach this, and json.dumps writes a tuple exactly as it writes a list.
    in_tuple = "[({1: 'number', '1': 'text'},)]"
    assert call(f"<parameter=opts>\n{in_tuple}\n</parameter>\n") == {"opts": in_tuple}


def test_malformed_schema_never_raises():
    """A client's schema can be malformed at every level this code reads -- "properties" not an object, a
    property's own schema not an object (`true`/`false` are legal JSON Schema, not refused here), anyOf/oneOf
    not a list -- and none of it should raise. Checked through parse_tool_call (both paths share
    _schema_properties and _declared_types, so this covers the streamed path's equivalent lookups too)."""
    # "properties" itself is not an object.
    schema_a = {"parameters": {"properties": ["not", "a", "dict"]}}
    assert _schema_properties(schema_a) == {}
    assert call("<parameter=note>\nhello\n</parameter>\n", schema=schema_a) == {"note": "hello"}
    # A property's own schema is the bare JSON Schema `true` (matches anything, declares no type).
    schema_b = {"parameters": {"properties": {"note": True}}}
    assert _declared_types(True) is None
    assert call("<parameter=note>\nTrue\n</parameter>\n", schema=schema_b) == {"note": True}
    # anyOf is present but not a list: a string (itself iterable -- passed even before any of this was guarded)
    # and a plain int (not iterable at all: `for branch in 7` would raise TypeError on the pre-hardening code,
    # which `(schema.get("anyOf") or schema.get("oneOf") or [])` alone does not catch).
    schema_c = {"parameters": {"properties": {"note": {"anyOf": "not-a-list"}}}}
    assert _declared_types({"anyOf": "not-a-list"}) is None
    assert call("<parameter=note>\nTrue\n</parameter>\n", schema=schema_c) == {"note": True}
    schema_d = {"parameters": {"properties": {"note": {"anyOf": 7}}}}
    assert _declared_types({"anyOf": 7}) is None
    assert call("<parameter=note>\nTrue\n</parameter>\n", schema=schema_d) == {"note": True}


def test_truncated_parameter_tag_ends_the_call_cleanly():
    # A <parameter= that is cut off before its own ">" used to raise ValueError at rest.index(">"); it should
    # end the call with whatever arguments were already read, the way other truncated calls are tolerated.
    tc = parse_tool_call("<function=f>noise<parameter=")
    assert tc.name == "f"
    assert tc.arguments == {}
    tc2 = parse_tool_call("<function=f>\n<parameter=note>\nhi\n</parameter>\n<parameter=tags")
    assert tc2.arguments == {"note": "hi"}


def test_stray_space_after_function_equals_is_stripped_in_both_paths():
    # "<function= f>": the whole parser already strips the name; the streamed path did not, so it looked up
    # " f" instead of "f" and found no schema for it. Both must agree.
    assert call("<parameter=note>\n42\n</parameter>\n", body_name="<function= f>") == {"note": "42"}
    assert streamed("<parameter=note>\n42\n</parameter>\n", body_name="<function= f>") == {"note": "42"}


def test_nested_union_of_only_strings_keeps_text():
    # anyOf nested inside anyOf, every branch "string": the union still collapses to just ["string"], so this
    # is read exactly like a plain "string" type -- on purpose, even for JSON's own "42" (differs from a
    # missing type or upstream's original behaviour, where JSON is read regardless; see typed_value).
    # This alone passes even with the recursive call removed (the nested branch would just contribute nothing,
    # and branch 1 alone already gives ["string"]) -- see test_nested_union_needs_recursion for one that doesn't.
    schema = {"parameters": {"properties": {
        "note": {"anyOf": [{"type": "string"}, {"anyOf": [{"type": "string"}]}]},
    }}}
    assert _declared_types(schema["parameters"]["properties"]["note"]) == ["string"]
    assert call("<parameter=note>\n42\n</parameter>\n", schema=schema) == {"note": "42"}


def test_nested_union_needs_recursion():
    # An outer "number" beside an inner anyOf [string, null]: the inner branch has no plain "type" of its own,
    # so collecting its type needs recursing into it. Without that recursion the inner branch would contribute
    # nothing, "string" would never join the declared types, and True (boolean, declared nowhere) would wrongly
    # convert instead of staying text.
    schema = {"parameters": {"properties": {
        "note": {"anyOf": [{"type": "number"}, {"anyOf": [{"type": "string"}, {"type": "null"}]}]},
    }}}
    assert _declared_types(schema["parameters"]["properties"]["note"]) == ["number", "string", "null"]
    assert call("<parameter=note>\nTrue\n</parameter>\n", schema=schema) == {"note": "True"}


def test_union_past_depth_limit_keeps_text():
    # 40 levels of anyOf wrapping a leaf "integer", deeper than _UNION_DEPTH (32): the recursion is cut off
    # before ever reaching that leaf, and the cutoff itself is read as allowing a string (the side that keeps
    # the text) rather than as undeclared (which would convert "42" freely).
    schema = {"type": "integer"}
    for _ in range(40):
        schema = {"anyOf": [schema]}
    full_schema = {"parameters": {"properties": {"note": schema}}}
    assert _declared_types(schema) == ["string"]
    assert call("<parameter=note>\n42\n</parameter>\n", schema=full_schema) == {"note": "42"}


def test_empty_anyof_does_not_hide_a_valid_oneof():
    # An empty anyOf must not shadow a sibling oneOf that actually says something.
    schema = {"anyOf": [], "oneOf": [{"type": "string"}, {"type": "null"}]}
    assert _declared_types(schema) == ["string", "null"]
    full_schema = {"parameters": {"properties": {"note": schema}}}
    assert call("<parameter=note>\nTrue\n</parameter>\n", schema=full_schema) == {"note": "True"}
    assert call("<parameter=note>\nNone\n</parameter>\n", schema=full_schema) == {"note": None}


def test_json_path_is_not_type_restricted():
    # The type-matching restriction only applies to the Python-reading paths (_PY_WORDS, the boolean fallback,
    # ast.literal_eval); valid JSON is read regardless of the declared type, exactly as upstream did.
    assert typed_value("true", ["string", "null"]) is True
    assert call("<parameter=note>\ntrue\n</parameter>\n", schema={"parameters": {"properties": {
        "note": {"anyOf": [{"type": "string"}, {"type": "null"}]}}}}) == {"note": True}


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


def streamed(params: str, schema=None, body_name: str | None = None):
    """The arguments a streaming client assembles from tool_args pieces (the server's stream_tools path)."""
    from front.frontend import OutputParser
    schema = schema if schema is not None else SCHEMA
    tag = body_name if body_name is not None else "<function=f>"
    p = OutputParser(thinking=False, tools=[{"name": "f", **schema}], stream_tools=True)
    text = f"<tool_call>\n{tag}\n{params}</function>\n</tool_call>"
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


def test_streamed_lone_surrogate_falls_back_to_text():
    raw = r'["\ud800"]'
    assert streamed(f"<parameter=tags>\n{raw}\n</parameter>\n") == {"tags": raw}


def test_streamed_non_string_dict_keys_fall_back_to_text():
    raw = "{1: 'number', '1': 'text'}"
    assert streamed(f"<parameter=opts>\n{raw}\n</parameter>\n") == {"opts": raw}
    nested = "{'a': [1, {2: 'x'}]}"
    assert streamed(f"<parameter=opts>\n{nested}\n</parameter>\n") == {"opts": nested}
    assert streamed("<parameter=opts>\n{'a': 1}\n</parameter>\n") == {"opts": {"a": 1}}
    in_tuple = "[({1: 'number', '1': 'text'},)]"
    assert streamed(f"<parameter=opts>\n{in_tuple}\n</parameter>\n") == {"opts": in_tuple}


def test_streamed_malformed_schema_never_raises():
    schema_a = {"parameters": {"properties": ["not", "a", "dict"]}}
    assert streamed("<parameter=note>\nhello\n</parameter>\n", schema=schema_a) == {"note": "hello"}
    schema_b = {"parameters": {"properties": {"note": True}}}
    assert streamed("<parameter=note>\nTrue\n</parameter>\n", schema=schema_b) == {"note": True}
    schema_c = {"parameters": {"properties": {"note": {"anyOf": "not-a-list"}}}}
    assert streamed("<parameter=note>\nTrue\n</parameter>\n", schema=schema_c) == {"note": True}
    schema_d = {"parameters": {"properties": {"note": {"anyOf": 7}}}}
    assert streamed("<parameter=note>\nTrue\n</parameter>\n", schema=schema_d) == {"note": True}


def test_streamed_nested_union_of_only_strings_keeps_text():
    schema = {"parameters": {"properties": {
        "note": {"anyOf": [{"type": "string"}, {"anyOf": [{"type": "string"}]}]},
    }}}
    assert streamed("<parameter=note>\n42\n</parameter>\n", schema=schema) == {"note": "42"}


def test_streamed_json_path_is_not_type_restricted():
    schema = {"parameters": {"properties": {"note": {"anyOf": [{"type": "string"}, {"type": "null"}]}}}}
    assert streamed("<parameter=note>\ntrue\n</parameter>\n", schema=schema) == {"note": True}
