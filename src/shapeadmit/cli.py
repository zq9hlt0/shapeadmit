"""Offline validation of declared tensor input metadata."""

import argparse
import json
import os
import stat
import sys

from .core import InvalidContract, check, common_request, compare

MAX_INPUT_BYTES = 256 * 1024


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise InvalidContract("duplicated JSON member")
        result[key] = value
    return result


def _invalid_constant(_value):
    raise InvalidContract("nonfinite JSON numbers are not supported")


def _read(path, label):
    def nonblocking(name, flags):
        return os.open(name, flags | getattr(os, "O_NONBLOCK", 0))

    try:
        with open(path, "rb", opener=nonblocking) as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                raise InvalidContract(f"{label}: expected a regular JSON file")
            raw = stream.read(MAX_INPUT_BYTES + 1)
        if len(raw) > MAX_INPUT_BYTES:
            raise InvalidContract(f"{label}: input byte limit exceeded")
        return json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_object,
            parse_constant=_invalid_constant,
        )
    except (OSError, UnicodeError, RecursionError, json.JSONDecodeError) as exc:
        raise InvalidContract(f"{label}: unreadable or invalid UTF-8 JSON") from exc


def _execute(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    compare_parser = sub.add_parser(
        "compare", help="Compare acceptance in both directions"
    )
    compare_parser.add_argument("baseline")
    compare_parser.add_argument("replacement")
    check_parser = sub.add_parser("check", help="Check one request's metadata")
    check_parser.add_argument("contract")
    check_parser.add_argument("request")
    common_parser = sub.add_parser(
        "common-request", help="Find a request both contracts admit"
    )
    common_parser.add_argument("left")
    common_parser.add_argument("right")
    args = parser.parse_args(argv)
    try:
        if args.mode == "compare":
            result = compare(
                _read(args.baseline, "baseline"), _read(args.replacement, "replacement")
            )
            passed = result["baseline_to_replacement"]["admitted"]
        elif args.mode == "common-request":
            result = common_request(
                _read(args.left, "left"), _read(args.right, "right")
            )
            passed = result["overlap"]
        else:
            result = check(
                _read(args.contract, "contract"), _read(args.request, "request")
            )
            passed = result["accepted"]
        text = json.dumps(result, ensure_ascii=True, sort_keys=True, indent=2) + "\n"
    except (ValueError, MemoryError, RecursionError) as exc:
        print(f"shapeadmit: invalid or incomplete input; {exc}", file=sys.stderr)
        return 2, False
    try:
        if sys.stdout.write(text) != len(text):
            raise OSError("short report write")
        sys.stdout.flush()
    except (OSError, ValueError, AttributeError):
        return 2, True
    return 0 if passed else 1, False


def main(argv=None):
    """Run without redirecting or closing application-owned output streams."""
    return _execute(argv)[0]


def entrypoint():
    code, failed_output = _execute(None)
    if failed_output:
        try:
            fd = sys.stdout.fileno()
            with open(os.devnull, "w") as fallback:
                os.dup2(fallback.fileno(), fd)
        except (OSError, ValueError, AttributeError):
            sys.stdout = None
    return code
