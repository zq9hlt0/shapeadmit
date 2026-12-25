# Shapeadmit

Check whether an old tensor input contract can be replaced without rejecting requests the old contract admitted. Pass declared shapes, dtypes and names as JSON. The comparison checks both directions and gives you an actual request for every failed direction. It neither loads nor runs a model.

Example: a model export used independent sequence lengths for `tokens` and `mask`. The replacement declares both lengths with the same symbol. The displayed ranks, dtypes, and dynamic axes all look the same, but the new contract rejects `tokens=[1,2]`, `mask=[1,1]`. Renaming a symbol, on the other hand, does not change which requests are admitted. [ONNX's shape annotation notes](https://onnx.ai/onnx/repo-docs/ShapeAnnotationSemantics.html) and [TensorRT's named dimensions](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/dynamic-shapes-basics.html) describe the shared-axis convention that motivates this check. This tool compares its own explicitly supplied metadata, not the behavior of those runtimes.

```sh
python -m pip install .
shapeadmit compare examples/baseline.json examples/replacement.json  # 1
shapeadmit check examples/baseline.json examples/request.json          # 0
shapeadmit check examples/replacement.json examples/request.json       # 1
shapeadmit common-request examples/baseline.json examples/replacement.json  # 0
```

`compare` exits 0 for equivalent or widened input admission, 1 for narrowed or incomparable. `check` exits 0 for an accepted request or 1 for a rejected request. `common-request` exits 0 when the two contracts admit at least one of the same requests, 1 when they admit none. All return JSON; exit 2 means malformed/unsupported input, CLI usage error, or report failure, never a verdict. Distinguish a nonzero process exit from a valid report when using this in CI. Inputs must be local regular UTF-8 JSON files up to 256 KiB, with unique member names.

## Find a shared smoke-test shape

`compare` answers whether every request admitted by one contract is admitted by the other. Two incomparable contracts can still share some requests, or share none. `common-request LEFT RIGHT` tells you which, without changing the `compare` or `check` reports. It also finds a request you can use to choose matching input shapes for both versions when planning an integration test:

```sh
shapeadmit common-request examples/baseline.json examples/replacement.json > overlap.json
# On exit 0, extract the request as a standalone JSON file, for example with jq:
jq '.request' overlap.json > common.json
shapeadmit check examples/baseline.json common.json
shapeadmit check examples/replacement.json common.json
```

The `shapeadmit-common-request-v1` report has `overlap`, `request`, `reason`, and `scope` fields in addition to `schema`. On overlap, `request` is concrete metadata and `reason` is null. Shapeadmit links axes that either contract requires to be equal, intersects their inclusive intervals, and picks the smallest allowed size in each group. It does not enumerate shapes. If there is no overlap, `request` is null and `reason` is the first structural mismatch or an `EMPTY_INTERVAL` with a representative input and axis for the conflicting group. Structural mismatches describe the right contract relative to the left. A shared request is a starting point for a test, not evidence that the two contracts are compatible overall or that either model will run it.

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

- Input names are exact and case-sensitive: all declared inputs must be provided, with no extra inputs. Dtypes are opaque lowercase ASCII tokens, matched exactly with no coercion or aliases. Empty shapes are scalars. Rank and dtype must match.
- Integer axes are fixed; `null` axes are independent and allow any dimension from 0 through 2,147,483,647 inclusive. Each string axis names a declared shared symbol. Its inclusive numeric interval is `[minimum, maximum]`, with null maximum meaning 2,147,483,647. Symbols are local to a contract; all occurrences of one symbol are equal, including across inputs. Every symbol must be used.
- Requests have `schema` and `inputs` only, using concrete integers on all axes. Up to 64 inputs and rank at most 16 per input. Input names are nonempty, at most 96 characters, and cannot contain C0/C1 controls or unpaired UTF-16 surrogates. Symbol names follow `[A-Za-z_][A-Za-z0-9_]{0,63}`; dtype tokens follow `[a-z][a-z0-9_]{0,31}`. Unknown fields are rejected.

To get a witness, look at `baseline_to_replacement.counterexample` and its `rejection`. The reverse direction is also returned, with a separate witness when it fails. If you only care that existing callers continue to work, check `baseline_to_replacement.admitted`, not the relation name. The JSON witness contains only metadata declared in the files and chosen dimension sizes, no tensor values.

## What a verdict means

After matching names, dtypes and ranks, each source-axis interval must fit the corresponding target interval. Each target equality must be forced by the source: either both axes reference one source variable or both independent source axes are pinned to the same singleton. These checks are necessary and sufficient for this language. A failed check can be shown by changing at most one source variable from its minimum assignment. Witnesses are rechecked against both contracts; the rejection in the report is the first failed rule in a deterministic walk, not every failure. Comparisons do not enumerate shapes.

This tool does not import model files, inspect graph operators, infer actual model signatures, predict runtime acceptance, compare outputs, check execution or memory, or support optional inputs, implicit casting, arithmetic expressions, multiple signature alternatives, or constraints between axes other than equality. Use integration tests against the actual replacement too.

Implementation, tests and documentation are AI-authored. No claim of user authorship or personal review is made.
