# Shapeadmit

Check whether an old tensor input contract can be replaced without rejecting requests the old contract admitted. Pass declared shapes, dtypes and names as JSON. The comparison checks both directions and gives you an actual request for every failed direction. It neither loads nor runs a model.

Example: a model export used independent sequence lengths for `tokens` and `mask`. The replacement declares both lengths with the same symbol. The displayed ranks, dtypes, and dynamic axes all look the same, but the new contract rejects `tokens=[1,2]`, `mask=[1,1]`. Renaming a symbol, on the other hand, does not change which requests are admitted. [ONNX's shape annotation notes](https://onnx.ai/onnx/repo-docs/ShapeAnnotationSemantics.html) and [TensorRT's named dimensions](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/dynamic-shapes-basics.html) describe the shared-axis convention that motivates this check. This tool compares its own explicitly supplied metadata, not the behavior of those runtimes.

```sh
python -m pip install .
shapeadmit compare examples/baseline.json examples/replacement.json  # 1
shapeadmit check examples/baseline.json examples/request.json          # 0
shapeadmit check examples/replacement.json examples/request.json       # 1
```

`compare` exits 0 for equivalent or widened input admission, 1 for narrowed or incomparable. `check` exits 0 for an accepted request or 1 for a rejected request. Both return JSON; exit 2 means malformed/unsupported input, CLI usage error, or report failure, never a compatibility verdict. Distinguish a nonzero process exit from a valid report when using this in CI. Inputs must be local regular UTF-8 JSON files up to 256 KiB, with unique member names.

## From an ONNX model

```sh
python -m pip install ".[onnx]"
shapeadmit from-onnx old/model.onnx > old.json
shapeadmit from-onnx new/model.onnx > new.json
shapeadmit compare old.json new.json
```

`from-onnx` reads the graph's input declarations: names, element types and shapes. A named dimension becomes a symbol with no upper bound, an unnamed one becomes `null`. A weight that is also listed among the inputs is a default the caller may override, so it is written with `"optional": true`; models older than IR 4 had to list every weight that way and cannot have them overridden, so there they are left out. Some exporters list every weight as an input in newer models too. Those are all overridable, so renaming or removing one narrows the contract, and more than 1,024 inputs or a name over 96 characters stops with exit 2. If no caller of yours feeds those weights, `from-onnx --fixed-weights` leaves them all out. No operator is inspected or run, and external weight files are not opened. A model says nothing about the smallest or largest size it really handles, so add those bounds to `symbols` yourself if you know them. Inputs that are not plain tensors, or that declare no rank, stop with exit 2.

## Contract format

```json
{
  "schema": 1,
  "inputs": {
    "tokens": {"dtype": "int64", "shape": ["batch", "length"]},
    "mask": {"dtype": "bool", "shape": ["batch", "length"]},
    "threshold": {"dtype": "float32", "shape": []}
  },
  "symbols": {"batch": [1, 16], "length": [1, null]}
}
```

- Input names are exact and case-sensitive: a request provides every declared input, except that one marked `"optional": true` may be left out, and no others. Dtypes are opaque lowercase ASCII tokens, matched exactly with no coercion or aliases. Empty shapes are scalars. Rank and dtype must match.
- Integer axes are fixed; `null` axes are independent and allow any dimension from 0 through 2,147,483,647 inclusive. Each string axis names a declared shared symbol. Its inclusive numeric interval is `[minimum, maximum]`, with null maximum meaning 2,147,483,647. Symbols are local to a contract; all occurrences of one symbol are equal, including across inputs. Every symbol must be used. A symbol name is compared as a whole string and never evaluated. Exported models can carry names such as `past_sequence_length + 1`; that is its own dimension, with no tie to `past_sequence_length`.
- Requests have `schema` and `inputs` only, using concrete integers on all axes. Up to 1,024 inputs and rank at most 16 per input. Input and symbol names are nonempty, at most 96 characters, and cannot contain C0/C1 controls or unpaired UTF-16 surrogates; dtype tokens follow `[a-z][a-z0-9_]{0,31}`. Unknown fields are rejected.

To get a witness, look at `baseline_to_replacement.counterexample` and its `rejection`. The reverse direction is also returned, with a separate witness when it fails. If you only care that existing callers continue to work, check `baseline_to_replacement.admitted`, not the relation name. The JSON witness contains only metadata declared in the files and chosen dimension sizes, no tensor values.

## What a verdict means

After matching names, dtypes and ranks, each source-axis interval must fit the corresponding target interval. Each target equality must be forced by the source: either both axes reference one source variable or both independent source axes are pinned to the same singleton. These checks are necessary and sufficient for this language. Removing an input, or requiring one that was optional or new, narrows the contract; adding an optional input or making one optional widens it. An omitted input constrains nothing, including the sizes its symbols would share, and the default's own shape is not read. A failed shape check can be shown by changing at most one source variable from its minimum assignment. Witnesses are rechecked against both contracts; the rejection in the report is the first failed rule in a deterministic walk, not every failure. Comparisons do not enumerate shapes.

Apart from the input declarations read by `from-onnx`, this tool does not read model files. It does not inspect graph operators, infer actual model signatures, predict runtime acceptance, compare outputs, check execution or memory, or support optional-typed values, implicit casting, arithmetic expressions, multiple signature alternatives, or constraints between axes other than equality. Use integration tests against the actual replacement too.
