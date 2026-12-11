# Scope and options

## Scope

- **Inference regions only.** Training regions are wrapped ahead-of-time by the
  compiler frontend: the forward pass goes through this backend, the backward
  pass stays traced.
- **Static shapes.** The optimization profile pins the sample shapes given at
  compile time; a different shape at run time runs uncompiled.
- **A failed engine build** runs the region uncompiled instead of failing the
  compile, unless `pass_through_build_failures=True` is passed in `options`.

## Options

Passed through `tp.compile(..., backend="tensorrt", options={...})`:

| Option | Default | Meaning |
| --- | --- | --- |
| `precision` | `"fp32"` | `"fp32"` or `"fp16"` tactic selection |
| `workspace_bytes` | builder default | workspace pool ceiling |
| `cache_dir` | `~/.cache/tensorplay-tensorrt` | serialized-engine directory; `None` disables the disk cache |
| `pass_through_build_failures` | `False` | raise on engine-build failure instead of falling back |

```python
optimized = tp.compile(
    model,
    backend="tensorrt",
    options={"precision": "fp16", "workspace_bytes": 1 << 30},
)
```
