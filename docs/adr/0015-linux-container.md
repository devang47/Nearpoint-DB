# 0015: Linux build and container image

Date: 2026-12-23. Status: accepted.

## Context
Trying Nearpoint needed an Apple Silicon Mac and a Rust toolchain. The
server didn't compile elsewhere: `storage::sys` reads memory use through
macOS-only calls. The Mac mini stays the only target for performance.

## Decision
- `storage::sys` gets Linux versions that parse `/proc/self/status` (no
  new `unsafe`). `phys_footprint` is `RssAnon + VmSwap`, which leaves out
  clean file pages as the macOS figure does. Linux keeps no peak of it,
  so the peak is `VmHWM` (peak RSS) and can overstate.
- `set_nocache` returns an `Unsupported` error on Linux: a benchmark that
  silently used the page cache would report wrong numbers.
- The `Dockerfile` builds only the server, as a non-root user, without
  `.cargo/config.toml`: `target-cpu=native` would tie the image to the
  build machine's CPU.

## Alternatives
- Ship macOS binaries only: no compiling, but still Macs only.
- `target-cpu=x86-64-v3` or `+dotprod` images: faster, but they crash on
  older CPUs, and there are no hand-written x86 kernels to gain from it.

## Consequences and limits
- x86-64 uses the scalar kernels. aarch64 uses NEON without `dotprod`.
- Numbers in RESULTS.md don't apply to the container.
- The image listens on all interfaces and the API has no authentication
  (docs/api.md): publish the port on `127.0.0.1` or put a proxy in front.
