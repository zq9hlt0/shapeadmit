import itertools
import json
import random
from pathlib import Path

import pytest

from shapeadmit import InvalidContract, check, compare
from shapeadmit.core import MAX_DIM

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def contract(a, b, *, symbols=None, dtype="int64"):
    return {
        "schema": 1,
        "inputs": {
            "a": {"dtype": dtype, "shape": a},
            "b": {"dtype": "bool", "shape": b},
        },
        "symbols": {} if symbols is None else symbols,
    }


def request(a, b, *, dtype="int64"):
    return {
        "schema": 1,
        "inputs": {
            "a": {"dtype": dtype, "shape": a},
            "b": {"dtype": "bool", "shape": b},
        },
    }


def witness(old, new):
    rv = compare(old, new)["baseline_to_replacement"]
    req = rv["counterexample"]
    assert not rv["admitted"]
    assert check(old, req)["accepted"]
    actual = check(new, req)
    assert not actual["accepted"]
    assert actual["rejection"] == rv["rejection"]
    return req, actual["rejection"]


def test_example():
    get = lambda f: json.loads((EXAMPLES / f).read_text())
    old, new, req = [
        get(f) for f in ("baseline.json", "replacement.json", "request.json")
    ]
    assert check(old, req)["accepted"]
    assert not check(new, req)["accepted"]
    assert compare(old, new)["relationship"] == "NARROWED"
    assert witness(old, new)[1]["code"] == "AXIS_EQUALITY"


def test_rename_order_and_singletons():
    old = contract(
        ["wide", 3, "wide"],
        [3, "singleton"],
        symbols={"wide": [0, None], "singleton": [3, 3]},
    )
    new = contract(
        ["x", "y", "x"], ["y", "y"], symbols={"x": [0, MAX_DIM], "y": [3, 3]}
    )
    new["inputs"] = dict(reversed(list(new["inputs"].items())))
    assert compare(old, new)["relationship"] == "EQUIVALENT"
    assert check(old, request([0, 3, 0], [3, 3]))["accepted"]


def test_boundary_and_scoped_override():
    old = contract(["x", "x"], ["x"], symbols={"x": [0, None]})
    new = contract([None, MAX_DIM - 1], [None])
    assert witness(old, new)[0] == request([0, 0], [0])
    cap = contract(["x", "x"], ["x"], symbols={"x": [0, MAX_DIM - 1]})
    assert witness(old, cap)[0] == request([MAX_DIM, MAX_DIM], [MAX_DIM])
    assert compare(cap, old)["relationship"] == "WIDENED"


def test_incomparable_and_dtype():
    old = contract(["x"], [], symbols={"x": [0, 2]})
    new = contract(["y"], [], symbols={"y": [1, 3]})
    assert compare(old, new)["relationship"] == "INCOMPARABLE"
    assert witness(old, new)[0] == request([0], [])
    assert witness(new, old)[0] == request([3], [])
    assert witness(old, contract([0], [], dtype="other"))[1]["code"] == "DTYPE"


def test_structural_reasons():
    old = contract([0], [])
    new = contract([0], [])
    del new["inputs"]["b"]
    assert witness(old, new)[1]["code"] == "UNEXPECTED_INPUT"
    assert witness(new, old)[1]["code"] == "MISSING_INPUT"
    assert witness(old, contract([0, 0], []))[1]["code"] == "RANK"


@pytest.mark.parametrize(
    "axis", [True, False, -1, MAX_DIM + 1, 1.0, {}, [], "undeclared"]
)
def test_invalid_axis(axis):
    with pytest.raises(InvalidContract):
        compare(contract([axis], []), contract([], []))
    with pytest.raises(InvalidContract):
        check(contract([None], []), request([axis], []))


@pytest.mark.parametrize("name", ["", "x\n", "x\x7f", "x\ud800", "x" * 97])
def test_invalid_name(name):
    obj = contract([], [])
    obj["inputs"][name] = obj["inputs"].pop("a")
    with pytest.raises(InvalidContract):
        compare(obj, contract([], []))


@pytest.mark.parametrize(
    "symbols,shape",
    [
        ({"x": [2, 1]}, ["x"]),
        ({"x": [True, None]}, ["x"]),
        ({"x": [0, 1]}, []),
        ({"": [0, 1]}, [""]),
        ({"x\n": [0, 1]}, ["x\n"]),
        ({"x" * 97: [0, 1]}, ["x" * 97]),
    ],
)
def test_invalid_symbol_table(symbols, shape):
    with pytest.raises(InvalidContract):
        compare(contract(shape, [], symbols=symbols), contract([], []))


def independent_language(model):
    language = set()
    for values in itertools.product(range(4), repeat=3):
        assigned = {}
        accepted = True
        rules = model["inputs"]["a"]["shape"] + model["inputs"]["b"]["shape"]
        for concrete, rule in zip(values, rules):
            if isinstance(rule, str):
                lo, hi = model["symbols"][rule]
                if (
                    assigned.setdefault(rule, concrete) != concrete
                    or not lo <= concrete <= hi
                ):
                    accepted = False
            elif rule != concrete:
                accepted = False
        if accepted:
            language.add(values)
    return language


def random_contract(rng):
    rules = [rng.choice([0, 1, 2, 3, "x", "y", "z"]) for _ in range(3)]
    symbols = {
        s: sorted((rng.randrange(4), rng.randrange(4)))
        for s in sorted(set(rules) & set("xyz"))
    }
    return contract(rules[:2], rules[2:], symbols=symbols)


def test_exhaustive_64_requests_per_seeded_pair():
    rng = random.Random(207173)
    for _ in range(900):
        old, new = random_contract(rng), random_contract(rng)
        old_lang, new_lang = independent_language(old), independent_language(new)
        report = compare(old, new)
        for direction, source, target in (
            ("baseline_to_replacement", old_lang, new_lang),
            ("replacement_to_baseline", new_lang, old_lang),
        ):
            item = report[direction]
            difference = source - target
            assert item["admitted"] == (not difference)
            if difference:
                inputs = item["counterexample"]["inputs"]
                key = tuple(inputs["a"]["shape"] + inputs["b"]["shape"])
                assert key in difference
            else:
                assert item["counterexample"] is None and item["rejection"] is None


def test_maximum_shape_no_enumeration():
    names = [f"input_{i}" for i in range(64)]
    old = {
        "schema": 1,
        "inputs": {name: {"dtype": "float64", "shape": [None] * 16} for name in names},
        "symbols": {},
    }
    new = {
        "schema": 1,
        "inputs": {name: {"dtype": "float64", "shape": ["d"] * 16} for name in names},
        "symbols": {"d": [0, None]},
    }
    assert compare(old, new)["relationship"] == "NARROWED"
    assert witness(old, new)[1]["code"] == "AXIS_EQUALITY"


def test_disjoint_range_uses_a_size_admitted_by_source():
    old = contract([9], [])
    new = contract(["x"], [], symbols={"x": [0, 1]})
    req, rejection = witness(old, new)
    assert req == request([9], [])
    assert rejection["code"] == "AXIS_RANGE"


def decoder_contract(layers, dtype="float32"):
    """Exported decoders declare a key and a value input for every layer."""
    inputs = {"input_ids": {"dtype": "int64", "shape": ["batch", "length"]}}
    for layer in range(layers):
        for part in ("key", "value"):
            inputs[f"past_key_values.{layer}.{part}"] = {
                "dtype": dtype,
                "shape": ["batch", 8, "past", 64],
            }
    symbols = {name: [0, None] for name in ("batch", "length", "past")}
    return {"schema": 1, "inputs": inputs, "symbols": symbols}


@pytest.mark.parametrize("layers", [37, 511])
def test_deep_decoder_signature_is_accepted(layers):
    same = compare(decoder_contract(layers), decoder_contract(layers))
    assert same["relationship"] == "EQUIVALENT"
    changed = compare(decoder_contract(layers), decoder_contract(layers, "float16"))
    assert changed["relationship"] == "INCOMPARABLE"


def test_input_count_is_still_bounded():
    with pytest.raises(InvalidContract, match="1 to 1024"):
        compare(decoder_contract(512), decoder_contract(512))


def test_exported_dimension_names_are_identifiers_not_arithmetic():
    # A GPT-2 decoder exported with its cache names the mask length this way.
    past, grown = "past_sequence_length", "past_sequence_length + 1"
    symbols = {past: [0, None], grown: [0, None]}
    exported = contract([grown], [past], symbols=symbols)
    assert compare(exported, exported)["relationship"] == "EQUIVALENT"
    # Nothing is evaluated, so the two lengths are unrelated dimensions.
    assert check(exported, request([7], [2]))["accepted"]
    tied = contract([past], [past], symbols={past: [0, None]})
    _, rejection = witness(exported, tied)
    assert rejection["code"] == "AXIS_EQUALITY"
    assert compare(tied, exported)["relationship"] == "WIDENED"
