"""Write a contract from the graph inputs an ONNX model declares.

Only declarations are read. No operator is inspected or run, and external
weight files are not opened.
"""

from .core import InvalidContract, _compile

# ONNX element types whose lowercase name is not the dtype token used here.
_DTYPES = {"FLOAT": "float32", "DOUBLE": "float64"}


def contract_from_onnx(path, *, fixed_weights=False):
    try:
        import onnx
    except ImportError:
        raise InvalidContract(
            'reading a model needs the onnx package: pip install "shapeadmit[onnx]"'
        ) from None
    try:
        model = onnx.load(path, load_external_data=False)
        graph = model.graph
    except Exception as exc:  # onnx raises protobuf and OS errors alike
        raise InvalidContract("model: unreadable or not an ONNX file") from exc

    # A weight that is also a graph input is a default the caller may override,
    # from IR 4 on. Before that every weight had to be listed among the inputs,
    # and it cannot be fed.
    weights = {item.name for item in graph.initializer}
    weights.update(item.values.name for item in graph.sparse_initializer)
    inputs, symbols = {}, {}
    for value in graph.input:
        has_default = value.name in weights
        if has_default and (fixed_weights or model.ir_version < 4):
            continue
        label = f"model input {value.name!r}"
        if value.type.WhichOneof("value") != "tensor_type":
            raise InvalidContract(f"{label}: only plain tensors are supported")
        tensor = value.type.tensor_type
        if value.name in inputs:
            raise InvalidContract(f"{label}: declared twice")
        if not tensor.HasField("shape"):
            raise InvalidContract(f"{label}: the model does not declare its rank")
        kind = onnx.TensorProto.DataType.Name(tensor.elem_type) if (
            tensor.elem_type in onnx.TensorProto.DataType.values()
        ) else "UNDEFINED"
        if kind == "UNDEFINED":
            raise InvalidContract(f"{label}: unknown element type")
        shape = []
        for dim in tensor.shape.dim:
            which = dim.WhichOneof("value")
            if which == "dim_value":
                shape.append(dim.dim_value)
            elif which == "dim_param" and dim.dim_param:
                # ONNX: one name is one size, across every input that uses it.
                shape.append(dim.dim_param)
                symbols[dim.dim_param] = [0, None]
            else:
                shape.append(None)
        inputs[value.name] = {"dtype": _DTYPES.get(kind, kind.lower()), "shape": shape}
        if has_default:
            inputs[value.name]["optional"] = True
    contract = {"schema": 1, "inputs": inputs, "symbols": symbols}
    _compile(contract)  # never write a contract that compare would refuse
    return contract
