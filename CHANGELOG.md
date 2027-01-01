# Changelog

## 0.2.0

- Mark a declared tensor input `"optional": true` to admit requests that omit it. The comparison accounts for omission: making an optional input required can narrow the contract, even when its shape and dtype stay the same.
- Generate a contract from an ONNX model's declared tensor inputs with `from-onnx`. Overridable weights are optional inputs; use `--fixed-weights` if callers do not supply those weights. For models older than ONNX IR 4, initializer inputs are always left out.
- Accept up to 1,024 inputs and treat exported dimension names such as `past_sequence_length + 1` as literal symbols, not expressions. Report why an input file was rejected.

## 0.1.0

Initial comparison of declared tensor input contracts, with concrete counterexamples for failed directions.
