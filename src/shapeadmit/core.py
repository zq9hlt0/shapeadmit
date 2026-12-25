"""Inclusion, intersection and witnesses for finite tensor shape contracts."""

import re
from dataclasses import dataclass

MAX_DIM = 2**31 - 1
MAX_INPUTS = 64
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


def _fields(record, required, label):
    if type(record) is not dict or record.keys() != required:
        raise InvalidContract(f"{label}: absent or unknown fields")


def _dimension(value):
    if type(value) is not int or not 0 <= value <= MAX_DIM:
        raise InvalidContract(f"dimensions must be integers in [0, {MAX_DIM}]")
    return value


def _name(value):
    if (
        type(value) is not str
        or not 1 <= len(value) <= MAX_NAME
        or any(
            ord(c) < 32 or 127 <= ord(c) < 160 or 0xD800 <= ord(c) <= 0xDFFF
            for c in value
        )
    ):
        raise InvalidContract(
            "input names must be bounded nonempty strings without controls"
        )


def _symbol(value):
    if type(value) is not str or not re.fullmatch(
        r"[A-Za-z_][A-Za-z0-9_]{0,63}", value
    ):
        raise InvalidContract("invalid symbol name")


def _dtype(value):
    if type(value) is not str or not re.fullmatch(r"[a-z][a-z0-9_]{0,31}", value):
        raise InvalidContract("dtype must be a lowercase ASCII token")


def _inputs(document, fields):
    _fields(document, fields, "document")
    if type(document["schema"]) is not int or document["schema"] != 1:
        raise InvalidContract("document: expected schema 1")
    items = document["inputs"]
    if type(items) is not dict or not 1 <= len(items) <= MAX_INPUTS:
        raise InvalidContract(f"expected 1 to {MAX_INPUTS} named inputs")
    for name, item in items.items():
        _name(name)
        _fields(item, {"dtype", "shape"}, "input")
        _dtype(item["dtype"])
        if type(item["shape"]) is not list or len(item["shape"]) > MAX_RANK:
            raise InvalidContract(f"shape must be a list of rank at most {MAX_RANK}")
    return sorted(items.items())


def _compile(contract):
    entries = _inputs(contract, {"schema", "inputs", "symbols"})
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
        signatures[name] = _Signature(item["dtype"], tuple(axes))
    if used != variables.keys():
        raise InvalidContract("all declared symbols must be used")
    return signatures


def _concrete(request):
    result = {}
    for name, item in _inputs(request, {"schema", "inputs"}):
        result[name] = (
            item["dtype"],
            tuple(_dimension(value) for value in item["shape"]),
        )
    return result


def _structure(signature, request):
    missing = signature.keys() - request.keys()
    if missing:
        return {"code": "MISSING_INPUT", "input": min(missing)}
    unexpected = request.keys() - signature.keys()
    if unexpected:
        return {"code": "UNEXPECTED_INPUT", "input": min(unexpected)}
    for name, spec in signature.items():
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
    default = _request(source, {})
    if _structure(target, default) is not None:
        return default
    for name, spec in target.items():
        for old, new in zip(source[name].axes, spec.axes):
            if old.lower < new.lower:
                return default
            if old.upper > new.upper:
                return _request(source, {old.slot: max(old.lower, new.upper + 1)})
    anchors = {}
    for name, spec in target.items():
        for old, new in zip(source[name].axes, spec.axes):
            first = anchors.setdefault(new.slot, old)
            override = _different(first, old)
            if override is not None:
                return _request(source, override)
    return None


def _request_document(concrete):
    return {
        "schema": 1,
        "inputs": {
            name: {"dtype": dtype, "shape": list(shape)}
            for name, (dtype, shape) in concrete.items()
        },
    }


def _direction(source, target):
    witness = _counterexample(source, target)
    if witness is None:
        return {"admitted": True, "counterexample": None, "rejection": None}
    rejection = _rejection(target, witness)
    if _rejection(source, witness) is not None or rejection is None:
        raise AssertionError("counterexample must satisfy source and violate target")
    return {
        "admitted": False,
        "counterexample": _request_document(witness),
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


def _common_assignment(left, right):
    mismatch = _structure(left, _request(right, {}))
    if mismatch is not None:
        return None, mismatch

    # Left slots already encode left equalities. Right-slot anchors link them
    # without treating equal slot numbers in different contracts as shared names.
    positions = [
        (name, index, old, new)
        for name, spec in left.items()
        for index, (old, new) in enumerate(zip(spec.axes, right[name].axes))
    ]
    parents = {old.slot: old.slot for _, _, old, _ in positions}

    def root(slot):
        while parents[slot] != slot:
            parents[slot] = parents[parents[slot]]
            slot = parents[slot]
        return slot

    anchors = {}
    for _, _, old, new in positions:
        anchor = anchors.setdefault(new.slot, old.slot)
        parents[root(old.slot)] = root(anchor)

    # Apply interval constraints only after the two sets of equalities are merged.
    bounds = {}
    for name, index, old, new in positions:
        group = root(old.slot)
        lo, hi, first_name, first_axis = bounds.get(group, (0, MAX_DIM, name, index))
        bounds[group] = (
            max(lo, old.lower, new.lower),
            min(hi, old.upper, new.upper),
            first_name,
            first_axis,
        )
    for lo, hi, name, axis in bounds.values():
        if lo > hi:
            return None, {
                "code": "EMPTY_INTERVAL",
                "input": name,
                "axis": axis,
                "minimum": lo,
                "maximum": hi,
            }

    values = {slot: bounds[root(slot)][0] for slot in parents}
    witness = _request(left, values)
    if _rejection(left, witness) is not None or _rejection(right, witness) is not None:
        raise AssertionError("common request must satisfy both contracts")
    return _request_document(witness), None


def common_request(left, right):
    """Find a concrete metadata-only request both declared contracts admit."""
    witness, reason = _common_assignment(_compile(left), _compile(right))
    return {
        "schema": "shapeadmit-common-request-v1",
        "overlap": witness is not None,
        "request": witness,
        "reason": reason,
        "scope": "declared tensor input metadata only, not model or runtime equivalence",
    }
