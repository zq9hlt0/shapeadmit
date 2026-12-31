import itertools
import json
import random

import pytest

from shapeadmit import InvalidContract, check, compare


def contract(inputs, symbols=None):
    return {"schema": 1, "inputs": inputs, "symbols": symbols or {}}


def item(shape, optional=False, dtype="int64"):
    spec = {"dtype": dtype, "shape": shape}
    if optional:
        spec["optional"] = True
    return spec


def request(**inputs):
    return {
        "schema": 1,
        "inputs": {k: {"dtype": "int64", "shape": v} for k, v in inputs.items()},
    }


@pytest.mark.parametrize(
    "old, new, relationship",
    [
        ({"x": item([1]), "s": item([1], True)}, {"x": item([1])}, "NARROWED"),
        ({"x": item([1])}, {"x": item([1]), "s": item([1], True)}, "WIDENED"),
        ({"x": item([1])}, {"x": item([1], True)}, "WIDENED"),
        ({"x": item([1], True)}, {"x": item([1])}, "NARROWED"),
        ({"x": item([1], True)}, {"x": item([1], True)}, "EQUIVALENT"),
        ({"x": item([1], True)}, {"y": item([1], True)}, "INCOMPARABLE"),
    ],
)
def test_optional_relationships(old, new, relationship):
    old, new = contract(old), contract(new)
    report = compare(old, new)
    assert report["relationship"] == relationship
    for key, source, target in (
        ("baseline_to_replacement", old, new),
        ("replacement_to_baseline", new, old),
    ):
        witness = report[key]["counterexample"]
        if witness is not None:
            assert check(source, witness)["accepted"]
            assert check(target, witness)["rejection"] == report[key]["rejection"]


def test_omitting_an_input_that_is_now_required():
    old = contract({"x": item([1], True)})
    new = contract({"x": item([1])})
    report = compare(old, new)["baseline_to_replacement"]
    assert report["counterexample"] == {"schema": 1, "inputs": {}}
    assert report["rejection"] == {"code": "MISSING_INPUT", "input": "x"}


def test_omitted_inputs_constrain_nothing():
    shared = contract({"x": item(["n"]), "s": item(["n"], True)}, {"n": [1, None]})
    assert check(shared, request(x=[5]))["accepted"]
    assert not check(shared, request(x=[5], s=[4]))["accepted"]
    assert not check(shared, request(x=[0]))["accepted"]


@pytest.mark.parametrize("value", [1, "true", None])
def test_optional_must_be_a_boolean(value):
    bad = contract({"x": {"dtype": "int64", "shape": [], "optional": value}})
    with pytest.raises(InvalidContract, match="true or false"):
        compare(bad, bad)


def test_requests_cannot_declare_optional():
    ok = contract({"x": item([])})
    bad = {"schema": 1, "inputs": {"x": item([], True)}}
    with pytest.raises(InvalidContract, match="unknown fields"):
        check(ok, bad)


def test_matches_enumeration_of_every_small_request():
    rng = random.Random(7)
    sizes = range(4)
    requests = []
    for count in range(4):
        for names in itertools.combinations("abc", count):
            for shape in itertools.product(sizes, repeat=count):
                requests.append(request(**{n: [v] for n, v in zip(names, shape)}))

    def draw():
        inputs, used = {}, set()
        for name in rng.sample("abc", rng.randint(1, 3)):
            axis = rng.choice(["p", "p", "q", 1, 2])
            used.update([axis] if isinstance(axis, str) else [])
            inputs[name] = item([axis], rng.random() < 0.5)
        symbols = {}
        for symbol in sorted(used):
            low = rng.randint(0, 2)
            symbols[symbol] = [low, rng.randint(low, 2)]
        return contract(inputs, symbols)

    for _ in range(600):
        old, new = draw(), draw()
        report = compare(old, new)
        accepted = [
            {json.dumps(r) for r in requests if check(c, r)["accepted"]}
            for c in (old, new)
        ]
        assert report["baseline_to_replacement"]["admitted"] == (
            accepted[0] <= accepted[1]
        ), (old, new)
        assert report["replacement_to_baseline"]["admitted"] == (
            accepted[1] <= accepted[0]
        ), (old, new)
