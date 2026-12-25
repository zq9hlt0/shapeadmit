import itertools
import json
import random
from pathlib import Path

import pytest

from shapeadmit import InvalidContract, check, common_request, compare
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
        ({"bad-name": [0, 1]}, ["bad-name"]),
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


def test_common_request_merges_both_equality_sets_before_checking_bounds():
    # Each aligned interval overlaps, but left ties a[0]=a[1] and right ties
    # a[1]=b[0]. This would require the whole component to be both 1 and 3.
    left = contract(["x", "x"], [3], symbols={"x": [0, 3]})
    right = contract([1, "y"], ["y"], symbols={"y": [0, 3]})
    result = common_request(left, right)
    assert not result["overlap"] and result["request"] is None
    assert result["reason"] == {
        "code": "EMPTY_INTERVAL",
        "input": "a",
        "axis": 0,
        "minimum": 3,
        "maximum": 1,
    }
    assert common_request(right, left) == result


@pytest.mark.parametrize("boundary", [0, MAX_DIM])
def test_common_request_at_closed_boundary(boundary):
    left = contract(["x", "x"], [None], symbols={"x": [0, None]})
    right = contract([None, boundary], [boundary])
    result = common_request(left, right)
    assert result["overlap"] and result["reason"] is None
    assert result["request"] == request([boundary, boundary], [boundary])
    assert check(left, result["request"])["accepted"]
    assert check(right, result["request"])["accepted"]
    assert common_request(right, left) == result


def test_common_request_does_not_share_symbol_names_across_contracts():
    left = contract(["d", 7], [], symbols={"d": [1, 1]})
    right = contract([1, "d"], [], symbols={"d": [7, 7]})
    assert common_request(left, right)["request"] == request([1, 7], [])


def test_common_request_distinguishes_overlapping_and_disjoint_incomparability():
    left = contract(["x"], [], symbols={"x": [2, 4]})
    overlapping = contract(["y"], [], symbols={"y": [3, 5]})
    disjoint = contract(["y"], [], symbols={"y": [5, 6]})
    assert compare(left, overlapping)["relationship"] == "INCOMPARABLE"
    assert compare(left, disjoint)["relationship"] == "INCOMPARABLE"
    assert common_request(left, overlapping)["request"] == request([3], [])
    assert not common_request(left, disjoint)["overlap"]


@pytest.mark.parametrize("code", ["MISSING_INPUT", "UNEXPECTED_INPUT", "DTYPE", "RANK"])
def test_common_request_structural_reasons(code):
    left = contract([], [])
    right = contract([], [])
    if code == "MISSING_INPUT":
        del right["inputs"]["b"]
    elif code == "UNEXPECTED_INPUT":
        del left["inputs"]["b"]
    elif code == "DTYPE":
        right["inputs"]["a"]["dtype"] = "int32"
    else:
        right["inputs"]["a"]["shape"] = [0]
    result = common_request(left, right)
    assert result["schema"] == "shapeadmit-common-request-v1"
    assert not result["overlap"] and result["request"] is None
    assert result["reason"]["code"] == code


def test_common_request_accepts_two_scalar_contracts():
    model = contract([], [])
    assert common_request(model, model)["request"] == request([], [])


def test_common_request_rejects_invalid_contract_even_if_structure_differs():
    with pytest.raises(InvalidContract):
        common_request(contract([], []), contract([-1], []))


def test_common_request_matches_64_requests_per_seeded_pair():
    rng = random.Random(190228)
    counts = [0, 0]
    for _ in range(900):
        left, right = random_contract(rng), random_contract(rng)
        both = independent_language(left) & independent_language(right)
        report = common_request(left, right)
        assert common_request(right, left) == report
        assert report["overlap"] == bool(both)
        counts[bool(both)] += 1
        if both:
            assert report["reason"] is None
            req = report["request"]
            assert tuple(
                req["inputs"]["a"]["shape"] + req["inputs"]["b"]["shape"]
            ) == min(both)
            assert check(left, req)["accepted"] and check(right, req)["accepted"]
        else:
            assert report["request"] is None
            assert report["reason"]["code"] == "EMPTY_INTERVAL"
    assert min(counts) >= 10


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
    common = common_request(old, new)["request"]
    assert common is not None
    assert all(spec["shape"] == [0] * 16 for spec in common["inputs"].values())


def test_disjoint_range_uses_a_size_admitted_by_source():
    old = contract([9], [])
    new = contract(["x"], [], symbols={"x": [0, 1]})
    req, rejection = witness(old, new)
    assert req == request([9], [])
    assert rejection["code"] == "AXIS_RANGE"
