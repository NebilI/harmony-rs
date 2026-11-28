# harmorust 0.1.1

* Fix source installs on Windows: the CLI build no longer passes `env=` to
  `system2()`, which Windows forwarded to cargo as a bogus subcommand.
  CLI execution also inherits the thread setting without passing `env=`.
* WebAssembly (webR) builds skip the CLI instead of failing; webR cannot run
  subprocesses, so `RunHarmony()` there reports a clear error.
* `harmorust Checks` CI now runs on Linux, macOS, and Windows.

# harmorust 0.1.0

First public release of the R package (version 0.1).

* `RunHarmony()` for a PCA matrix, a Seurat object, or a SingleCellExperiment.
* `harmony_options()` and `HarmonyConvergencePlot()` match the immunogenomics
  Harmony public surface.
* Source installs compile the Rust CLI with Cargo and place it in the package
  `bin` directory so `install.packages("harmorust")` from
  [r-universe](https://NebilI.r-universe.dev) works without a separate
  `HARMORUST_BIN`.
