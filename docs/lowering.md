# How it lowers

The canonical captured graph is translated into TensorRT layers directly by a
node-by-node interpreter: each supported operation has one converter registered
by name.

- **Constants** are frozen with explicit dtypes — a Python number feeding a
  float tensor arrives as that tensor's float.
- **Binary operands** are rank-aligned before the layer, so broadcasting is
  resolved once at build time rather than at run time.
- **An operation without a converter** leaves the region uncompiled instead of
  failing the compile: the region runs on its interpreter and the rest of the
  program is unaffected.
- **Engines are content-addressed on disk** by graph, shapes, settings and the
  TensorRT build, so a rebuild only happens when something that could change
  the binary changed.
- **Execution addresses buffers by raw device pointer**: CUDA inputs stay in
  device memory end to end, host regions stage through the device and return
  host results, and launches land on TensorPlay's current stream.
