"""Inclusion and concrete counterexamples for finite tensor shape contracts."""

import re
from dataclasses import dataclass

MAX_DIM = 2**31 - 1
# A decoder exported with its key/value cache declares two inputs per layer.
MAX_INPUTS = 1024
MAX_RANK = 16
MAX_NAME = 96
MAX_SYMBOLS = MAX_INPUTS * MAX_RANK


class InvalidContract(ValueError):
    """A document is malformed or outside the admitted metadata model."""


@dataclass(frozen=True)
class _Variable:
    slot: int
    lower: int
    upper: int


@dataclass(frozen=True)
class _Signature:
    dtype: str
    axes: tuple[_Variable, ...]
    optional: bool  # a request may leave this input out


def _fields(record, required, label):
    if type(record) is not dict or record.keys() != required:
        raise InvalidContract(f"{label}: absent or unknown fields")


def _dimension(value):
    if type(value) is not int or not 0 <= value <= MAX_DIM:
        raise InvalidContract(f"dimensions must be integers in [0, {MAX_DIM}]")
    return value


def _name(value, label="input names"):
    if (
        type(value) is not str
        or not 1 <= len(value) <= MAX_NAME
        or any(
            ord(c) < 32 or 127 <= ord(c) < 160 or 0xD800 <= ord(c) <= 0xDFFF
            for c in value
        )
    ):
        raise InvalidContract(
            f"{label} must be bounded nonempty strings without controls"
        )


def _symbol(value):
    # Exporters write names such as "past_sequence_length + 1". A symbol is only
    # an identifier: equal strings are one dimension, and nothing is evaluated.
    _name(value, "symbol names")


def _dtype(value):
    if type(value) is not str or not re.fullmatch(r"[a-z][a-z0-9_]{0,31}", value):
        raise InvalidContract("dtype must be a lowercase ASCII token")


def _inputs(document, fields, *, contract):
    _fields(document, fields, "document")
    if type(document["schema"]) is not int or document["schema"] != 1:
        raise InvalidContract("document: expected schema 1")
    items = document["inputs"]
    # A request can be empty, when every input it could name is optional.
    fewest = 1 if contract else 0
    if type(items) is not dict or not fewest <= len(items) <= MAX_INPUTS:
        raise InvalidContract(f"expected {fewest} to {MAX_INPUTS} named inputs")
    for name, item in items.items():
        _name(name)
        expected = {"dtype", "shape"}
        if contract and type(item) is dict and "optional" in item:
            expected.add("optional")
            if type(item["optional"]) is not bool:
                raise InvalidContract("optional must be true or false")
        _fields(item, expected, "input")
        _dtype(item["dtype"])
        if type(item["shape"]) is not list or len(item["shape"]) > MAX_RANK:
            raise InvalidContract(f"shape must be a list of rank at most {MAX_RANK}")
    return sorted(items.items())


def _compile(contract):
    entries = _inputs(contract, {"schema", "inputs", "symbols"}, contract=True)
    declared = contract["symbols"]
    if type(declared) is not dict or len(declared) > MAX_SYMBOLS:
        raise InvalidContract("symbols must be a bounded object")
    variables = {}
    next_slot = 0
    for label, bounds in declared.items():
        _symbol(label)
        if type(bounds) is not list or len(bounds) != 2:
            raise InvalidContract("symbol bounds must be [minimum, maximum or null]")
        lo = _dimension(bounds[0])
        hi = MAX_DIM if bounds[1] is None else _dimension(bounds[1])
        if lo > hi:
            raise InvalidContract("symbol minimum exceeds its maximum")
        variables[label] = _Variable(next_slot, lo, hi)
        next_slot += 1
    signatures, used = {}, set()
    for name, item in entries:
        axes = []
        for value in item["shape"]:
            if type(value) is str:
                if value not in variables:
                    raise InvalidContract("shape uses an undeclared symbol")
                used.add(value)
                axes.append(variables[value])
            else:
                lo, hi = (0, MAX_DIM) if value is None else (_dimension(value), value)
                axes.append(_Variable(next_slot, lo, hi))
                next_slot += 1
        signatures[name] = _Signature(
            item["dtype"], tuple(axes), item.get("optional", False)
        )
    if used != variables.keys():
        raise InvalidContract("all declared symbols must be used")
    return signatures


def _concrete(request):
    result = {}
    for name, item in _inputs(request, {"schema", "inputs"}, contract=False):
        result[name] = (
            item["dtype"],
            tuple(_dimension(value) for value in item["shape"]),
        )
    return result


def _required(signature):
    return {name for name, spec in signature.items() if not spec.optional}


def _structure(signature, request):
    missing = _required(signature) - request.keys()
    if missing:
        return {"code": "MISSING_INPUT", "input": min(missing)}
    unexpected = request.keys() - signature.keys()
    if unexpected:
        return {"code": "UNEXPECTED_INPUT", "input": min(unexpected)}
    for name, spec in signature.items():
        if name not in request:
            continue
        dtype, axes = request[name]
        if dtype != spec.dtype:
            return {
                "code": "DTYPE",
                "input": name,
                "expected": spec.dtype,
                "observed": dtype,
            }
        if len(axes) != len(spec.axes):
            return {
                "code": "RANK",
                "input": name,
                "expected": len(spec.axes),
                "observed": len(axes),
            }
    return None


def _rejection(signature, request):
    structural = _structure(signature, request)
    if structural is not None:
        return structural
    seen = {}
    for name, spec in signature.items():
        if name not in request:
            continue
        for index, (rule, size) in enumerate(zip(spec.axes, request[name][1])):
            if not rule.lower <= size <= rule.upper:
                return {
                    "code": "AXIS_RANGE",
                    "input": name,
                    "axis": index,
                    "minimum": rule.lower,
                    "maximum": rule.upper,
                    "observed": size,
                }
            anchor = seen.setdefault(rule.slot, (name, index, size))
            if anchor[2] != size:
                return {
                    "code": "AXIS_EQUALITY",
                    "input": name,
                    "axis": index,
                    "observed": size,
                    "equal_to": {
                        "input": anchor[0],
                        "axis": anchor[1],
                        "observed": anchor[2],
                    },
                }
    return None


def check(contract, request):
    """Return whether a concrete metadata-only request fits a declared contract."""
    reason = _rejection(_compile(contract), _concrete(request))
    return {
        "schema": "shapeadmit-check-v1",
        "accepted": reason is None,
        "rejection": reason,
    }


def _request(signature, overrides):
    return {
        name: (
            spec.dtype,
            tuple(overrides.get(axis.slot, axis.lower) for axis in spec.axes),
        )
        for name, spec in signature.items()
    }


def _different(left, right):
    if left.slot == right.slot:
        return None
    if left.lower != right.lower:
        return {}
    if left.upper > left.lower:
        return {left.slot: left.lower + 1}
    if right.upper > right.lower:
        return {right.slot: right.lower + 1}
    return None


def _counterexample(source, target):
    # Feeding every input the source declares applies the most constraints.
    default = _request(source, {})
    newly_required = _required(target) - _required(source)
    if newly_required:
        return {k: v for k, v in default.items() if k not in newly_required}
    if _structure(target, default) is not None:
        return default
    # optional target inputs the source never feeds place no constraint
    shared = [(name, spec) for name, spec in target.items() if name in source]
    for name, spec in shared:
        for old, new in zip(source[name].axes, spec.axes):
            if old.lower < new.lower:
                return default
            if old.upper > new.upper:
                return _request(source, {old.slot: max(old.lower, new.upper + 1)})
    anchors = {}
    for name, spec in shared:
        for old, new in zip(source[name].axes, spec.axes):
            first = anchors.setdefault(new.slot, old)
            override = _different(first, old)
            if override is not None:
                return _request(source, override)
    return None


def _direction(source, target):
    witness = _counterexample(source, target)
    if witness is None:
        return {"admitted": True, "counterexample": None, "rejection": None}
    rejection = _rejection(target, witness)
    if _rejection(source, witness) is not None or rejection is None:
        raise AssertionError("counterexample must satisfy source and violate target")
    return {
        "admitted": False,
        "counterexample": {
            "schema": 1,
            "inputs": {
                k: {"dtype": dt, "shape": list(shape)}
                for k, (dt, shape) in witness.items()
            },
        },
        "rejection": rejection,
    }


def compare(baseline, replacement):
    """Compare accepted named tensor input metadata in both directions."""
    old, new = _compile(baseline), _compile(replacement)
    forward, reverse = _direction(old, new), _direction(new, old)
    relation = {
        (True, True): "EQUIVALENT",
        (True, False): "WIDENED",
        (False, True): "NARROWED",
        (False, False): "INCOMPARABLE",
    }
    return {
        "schema": "shapeadmit-comparison-v1",
        "relationship": relation[(forward["admitted"], reverse["admitted"])],
        "baseline_to_replacement": forward,
        "replacement_to_baseline": reverse,
        "scope": "declared tensor input metadata only, not model or runtime equivalence",
    }
