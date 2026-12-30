import json

import pytest

from shapeadmit.cli import main

onnx = pytest.importorskip("onnx")
from onnx import TensorProto, helper  # noqa: E402


def model(tmp_path, inputs, initializers=(), name="m.onnx"):
    graph = helper.make_graph([], "g", inputs, [], list(initializers))
    path = tmp_path / name
    path.write_bytes(helper.make_model(graph).SerializeToString())
    return path


def tensor(name, shape, kind=TensorProto.INT64):
    return helper.make_tensor_value_info(name, kind, shape)


def run(capsys, *args):
    code = main(list(map(str, args)))
    out, err = capsys.readouterr()
    return code, (json.loads(out) if out else None), err


def test_declarations_become_a_contract(tmp_path, capsys):
    path = model(
        tmp_path,
        [
            tensor("ids", ["batch", "past + 1"]),
            tensor("x", ["batch", None, 4], TensorProto.FLOAT),
            tensor("flag", [], TensorProto.BOOL),
            tensor("weight", [2], TensorProto.FLOAT),
        ],
        [helper.make_tensor("weight", TensorProto.FLOAT, [2], [0.0, 1.0])],
    )
    code, contract, _ = run(capsys, "from-onnx", path)
    assert code == 0
    assert contract == {
        "schema": 1,
        "inputs": {
            "ids": {"dtype": "int64", "shape": ["batch", "past + 1"]},
            "x": {"dtype": "float32", "shape": ["batch", None, 4]},
            "flag": {"dtype": "bool", "shape": []},
        },
        "symbols": {"batch": [0, None], "past + 1": [0, None]},
    }


def test_a_newly_shared_name_narrows_the_contract(tmp_path, capsys):
    paths = []
    for stem, second in (("old", "mask_length"), ("new", "length")):
        path = model(
            tmp_path,
            [tensor("ids", ["length"]), tensor("mask", [second])],
            name=stem + ".onnx",
        )
        _, contract, _ = run(capsys, "from-onnx", path)
        paths.append(tmp_path / (stem + ".json"))
        paths[-1].write_text(json.dumps(contract))
    code, report, _ = run(capsys, "compare", *paths)
    assert code == 1 and report["relationship"] == "NARROWED"


@pytest.mark.parametrize(
    "inputs, reason",
    [
        ([helper.make_tensor_value_info("x", TensorProto.INT64, None)], "rank"),
        (
            [helper.make_value_info("x", helper.make_sequence_type_proto(
                helper.make_tensor_type_proto(TensorProto.INT64, [1])))],
            "plain tensors",
        ),
        ([tensor("x", [1], 0)], "element type"),
        ([], "named inputs"),
        ([tensor("x", [1] * 17)], "rank"),
    ],
)
def test_models_outside_the_contract_language(tmp_path, capsys, inputs, reason):
    code, out, err = run(capsys, "from-onnx", model(tmp_path, inputs))
    assert code == 2 and out is None and reason in err


@pytest.mark.parametrize("payload", [b"not a model \xff\xff", None])
def test_unreadable_model(tmp_path, capsys, payload):
    path = tmp_path / "bad.onnx"
    if payload is not None:
        path.write_bytes(payload)
    code, out, err = run(capsys, "from-onnx", path)
    assert code == 2 and out is None and "not an ONNX file" in err


def test_missing_package_is_explained(tmp_path, capsys, monkeypatch):
    monkeypatch.setitem(__import__("sys").modules, "onnx", None)
    code, _, err = run(capsys, "from-onnx", tmp_path / "m.onnx")
    assert code == 2 and "shapeadmit[onnx]" in err
