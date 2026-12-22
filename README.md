# Phasic

## Supported platforms

| Platform | Status |
|---|---|
| Linux x86_64 | Supported and tested (pixi build; cluster and `ubuntu-latest` CI) |
| macOS arm64 | Supported and tested (pixi build; `macos-latest` CI) |
| Linux aarch64 | Wheels built (manylinux_2_28 under QEMU, GCC); not tested |
| Windows x86_64 | Wheels built; core API only. The runtime-compiled routes (`Graph.pmf_from_cpp`, `Graph.moments_from_graph`) assume `/tmp`, `g++`/`cc` and POSIX `mmap` and are not supported there |

"Tested" means the pixi environment built with `pixi run install-dev`. The
released manylinux_2_28 wheels and the conda packages are built with other
toolchains and are not run through the test suite.
