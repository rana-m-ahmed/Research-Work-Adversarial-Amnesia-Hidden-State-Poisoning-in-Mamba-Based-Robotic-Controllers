# Managed GCC repair and verification boundary

The pinned standalone Python records Clang and `/install` build paths, while
the failed Kaggle session has GCC/G++ and all three Linux input headers.
`hispa.runtime.v5_build` selects explicit GCC/G++, validates GCC 9–14 against
Torch 2.10 and CUDA 12.8, resolves headers from the target interpreter's actual base prefix,
preserves CUDA library paths, and supplies C/C++/linker flags to every build.
No dependency pin, scientific configuration, authorization or custody receipt
changes. No Linux header installation or package substitution is required.

Sources: [standalone Python build-path/compiler quirks](https://gregoryszorc.com/docs/python-build-standalone/main/quirks.html),
[CUDA 12.8 host compiler policy](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-installation-guide-linux/index.html#host-compiler-support-policy),
[Torch 2.10 GCC/C++17 minimum](https://github.com/pytorch/pytorch/blob/v2.10.0/c10/util/C%2B%2B17.h),
[evdev 2.0.0 source identity](https://pypi.org/pypi/evdev/2.0.0/json),
[EGL-probe 1.0.2 source identity](https://pypi.org/pypi/egl-probe/1.0.2/json).

Checks precede CUDA downloads: Python.h/Linux headers, compiler versions, free
space, C/C++ compilation, extension loading, checksum verification, native wheel
builds and imports. Native builds use fixed source date and path-remapping flags;
pip/runtime bytecode writes are disabled. The existing scientific payload hash
algorithm is unchanged and includes native binaries. CI independently builds
both native packages twice and compares that exact installed-payload algorithm.
EGL-probe's upstream wheel also ships its full CMake build directory. Its
diagnostic text contains absolute attempt paths, random CMake target names and
random GCC temporary names. Wheel packaging normalizes only those diagnostic
strings and regenerates RECORD; every file is retained and all ELF/executable
bytes remain unchanged. Original wheels, source trees, verbose logs and the
per-file before/after hash receipt are preserved outside Git for inspection.

The `no-clang-native-regression` CI job uses a Debian container with GCC/G++,
Linux headers and CMake, without Clang. It preserves the original Clang failure,
negative stale-header compile, successful native builds, full compiler logs and
payload comparison. `managed-runtime-resolution` additionally installs the full
pinned CUDA/robotics stack from a Python 3.13 host; it has no GPU and does not
claim Mamba/CUDA execution. It verifies each CUDA package's pinned version and
RECORD payload hashes, repeats native/dependency setup using a dry-run plan
that rejects any CUDA reinstallation, then compares the retained CUDA payloads.
Portable CI runs the full suite, repository audit,
deterministic notebook regeneration and clean-checkout checks. CI artifacts
are diagnostics, not scientific evidence or release approval.

Append the recovery cell from `notebooks/recovery/HISPA_V5_SETUP_RECOVERY.ipynb`
to the still-running failed release notebook. It updates only a clean main
clone, refuses changed install pins, verifies installed CUDA versions and every
recorded payload hash, then reuses those installations. Numbered recovery logs
preserve old attempts. The receipt says `SETUP_RECOVERY_PASS`, never release
PASS; no preparation marker is emitted and the managed worker rejects recovery.
Save the receipt and logs, then use a fresh private no-data T4 x2 session for
`KAGGLE_V5_MANAGED_RELEASE_CERTIFICATION.ipynb`. Full Mamba compilation and the
existing release canaries must pass there; keep its Mamba diagnostic sidecars
alongside the unchanged certification artifacts.

The final portable/Linux audit results and source SHA are delivered separately.
The operator's live Kaggle recovery and fresh GPU/Mamba release check remain
pending until their actual outputs are reviewed. Progress is repaired setup,
fresh release certification, independent release approval, C0 A/B match,
independent runtime approval, then C1. Automatic evidence delivery and private
custody continue through the canonical stage notebooks.
