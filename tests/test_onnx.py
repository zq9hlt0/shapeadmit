import json

import pytest

from shapeadmit import check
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
            "weight": {"dtype": "float32", "shape": [2], "optional": True},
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


def scaled(tmp_path, stem, *, ir=9, as_input=True, sparse=False):
    """y = x * scale, with scale's default stored in the model."""
    inputs = [tensor("x", ["n"], TensorProto.FLOAT)]
    if as_input:
        inputs.append(tensor("scale", [2], TensorProto.FLOAT))
    dense = helper.make_tensor("scale", TensorProto.FLOAT, [2], [2.0, 2.0])
    kwargs, initializers = {}, [dense]
    if sparse:
        indices = helper.make_tensor("scale_at", TensorProto.INT64, [2], [0, 1])
        values = helper.make_tensor("scale", TensorProto.FLOAT, [2], [2.0, 2.0])
        kwargs["sparse_initializer"] = [
            helper.make_sparse_tensor(values, indices, [2])
        ]
        initializers = []
    graph = helper.make_graph(
        [helper.make_node("Mul", ["x", "scale"], ["y"])],
        "g",
        inputs,
        [tensor("y", None, TensorProto.FLOAT)],
        initializers,
        **kwargs,
    )
    built = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 12)])
    built.ir_version = ir
    path = tmp_path / f"{stem}.onnx"
    path.write_bytes(built.SerializeToString())
    return path


def contract_of(tmp_path, capsys, path):
    code, contract, _ = run(capsys, "from-onnx", path)
    assert code == 0
    out = tmp_path / (path.stem + ".json")
    out.write_text(json.dumps(contract))
    return out, contract


@pytest.mark.parametrize("sparse", [False, True])
def test_fixing_an_overridable_default_narrows(tmp_path, capsys, sparse):
    old, contract = contract_of(
        tmp_path, capsys, scaled(tmp_path, "old", sparse=sparse)
    )
    new, _ = contract_of(tmp_path, capsys, scaled(tmp_path, "new", as_input=False))
    assert contract["inputs"]["scale"]["optional"] is True
    code, report, _ = run(capsys, "compare", old, new)
    assert code == 1 and report["relationship"] == "NARROWED"
    code, report, _ = run(capsys, "compare", new, old)
    assert code == 0 and report["relationship"] == "WIDENED"


@pytest.mark.parametrize("ir, overridable", [(3, False), (4, True), (9, True)])
def test_agrees_with_onnxruntime(tmp_path, capsys, ir, overridable):
    ort = pytest.importorskip("onnxruntime")
    np = pytest.importorskip("numpy")
    path = scaled(tmp_path, "m", ir=ir)
    _, contract = contract_of(tmp_path, capsys, path)
    assert ("scale" in contract["inputs"]) is overridable
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    ones = np.ones(2, np.float32)
    session.run(None, {"x": ones})
    for name, value in (("scale", ones), ("scale", np.ones(3, np.float32))):
        feeds = {"x": ones, name: value}
        asked = {
            "schema": 1,
            "inputs": {
                k: {"dtype": "float32", "shape": list(v.shape)}
                for k, v in feeds.items()
            },
        }
        try:
            session.run(None, feeds)
            accepted = True
        except Exception:  # onnxruntime raises several unrelated types
            accepted = False
        assert check(contract, asked)["accepted"] is accepted


def test_fixed_weights_leaves_every_default_out(tmp_path, capsys):
    name = "w" * 120  # too long for a contract, common in exported weights
    path = model(
        tmp_path,
        [tensor("x", [2]), tensor(name, [2])],
        [helper.make_tensor(name, TensorProto.INT64, [2], [1, 1])],
    )
    assert run(capsys, "from-onnx", path)[0] == 2
    code, out, _ = run(capsys, "from-onnx", "--fixed-weights", path)
    assert code == 0
    assert list(out["inputs"]) == ["x"]
