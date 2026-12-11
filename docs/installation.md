# Installation

```bash
pip install tensorplay tensorrt
pip install tensorplay-tensorrt
```

`tensorrt` is NVIDIA's Python package; it ships the builder and runtime this
backend loads. TensorPlay itself must be installed in the same environment.

## Verifying the registration

```python
from importlib.metadata import entry_points

names = [e.name for e in entry_points(group="tensorplay_compiler_backends")]
print(names)          # includes "tensorrt"
```

Registration only announces the name; an engine still builds against the
TensorRT libraries present on the machine.

## Tests

```bash
pip install -e ".[dev]"
pytest tests/
```

Engine and numeric tests need a CUDA device and the `tensorrt` package, and
skip when either is absent.
