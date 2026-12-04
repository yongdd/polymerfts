# Installation

You need Conda and a C++20 compiler. [Miniforge](https://github.com/conda-forge/miniforge)
provides Conda with conda-forge as its default channel; on Windows, also see
[Windows](#windows). Start by cloning the repository.

## 1. Create the Environment

```bash
git clone https://github.com/yongdd/polymerfts.git
cd polymerfts
conda env create -f environment.yml
conda activate polymerfts
```

The environment uses the conda-forge channel and Python 3.15, with OpenBLAS for
LAPACKE and spglib with its C library.
Python 3.15 runs in UTF-8 mode, so output redirected to a file keeps symbols such as
χN on Windows as well; with Python 3.11-3.14 on Windows, characters the console
encoding lacks are written as escapes such as `₀` unless `PYTHONUTF8=1` is set.

## 2. Build a Wheel with MKL or FFTW

Run **one** of the following blocks. Neither FFT library is included in the base
environment.

For GPU support, make CUDA 12.2+ `nvcc` available on PATH **before this step**.
CUDA is then detected automatically; see [GPU setup](#gpu-setup) for details.

**MKL**

```bash
conda install --override-channels -c conda-forge --freeze-installed mkl-devel=2026.1.0
CMAKE_PREFIX_PATH="$CONDA_PREFIX" python -m pip wheel . --no-deps --wheel-dir dist \
    -Ccmake.define.POLYMERFTS_USE_MKL=ON -Ccmake.define.POLYMERFTS_USE_FFTW=OFF
```

**FFTW**

```bash
conda install --override-channels -c conda-forge --freeze-installed fftw=3.3.11
CMAKE_PREFIX_PATH="$CONDA_PREFIX" python -m pip wheel . --no-deps --wheel-dir dist \
    -Ccmake.define.POLYMERFTS_USE_MKL=OFF -Ccmake.define.POLYMERFTS_USE_FFTW=ON
```

FFTW-enabled binary distributions must comply with its
[GPL terms](#gpl-license-warning-fftw).

## 3. Install and Verify

```bash
python -m pip install --no-deps --force-reinstall dist/polymerfts-0.11.0-*.whl
python -c "from polymerfts import PlatformSelector; print(PlatformSelector.avail_platforms())"
```

You can now run the [Quick Start](QuickStart.md) examples.
Rebuild and reinstall the wheel to update the package. Pip tracks its installed
files, including removal of modules dropped by a newer version.

## Optional Settings

<details>
<summary>GPU setup</summary>

### GPU Setup

Install a CUDA 12.2+ toolkit and compatible NVIDIA driver. The Conda environment
does not include `nvcc`. For example, before building:

```bash
export PATH=/usr/local/cuda-12.4/bin:$PATH
```

The default `POLYMERFTS_USE_CUDA=AUTO` builds CUDA when the toolchain is usable.
Use `ON` to require CUDA or `OFF` for a CPU-only build. A CUDA-only configuration
needs neither MKL nor FFTW:

```bash
CMAKE_PREFIX_PATH="$CONDA_PREFIX" python -m pip wheel . --no-deps --wheel-dir dist \
    -Ccmake.define.POLYMERFTS_USE_MKL=OFF -Ccmake.define.POLYMERFTS_USE_FFTW=OFF \
    -Ccmake.define.POLYMERFTS_USE_CUDA=ON
```

To see the available platforms after installation:

```bash
python -c "from polymerfts import PlatformSelector; print(PlatformSelector.avail_platforms())"
```

`cuda` requires both a compiled CUDA backend and a visible GPU.

With [CuPy](https://cupy.dev) installed for the same CUDA major version, L-FTS on the `cuda`
platform keeps the fields of its saddle-point search in GPU memory
([`use_cupy`](../references/Parameters.md#other-l-fts-options)):

```bash
conda install -c conda-forge cupy        # or: python -m pip install cupy-cuda12x
```

</details>

<details>
<summary>Windows</summary>

### Windows

Install Visual Studio 2022 or newer with the **Desktop development with C++**
workload, and [Miniforge](https://github.com/conda-forge/miniforge). Run the steps
above in an **x64 Native Tools Command Prompt** after `conda activate polymerfts`;
the Conda commands are the same. In `cmd`, set variables with `set` and continue
lines with `^`. Select the Ninja generator on the command line: the Visual Studio
generator builds CUDA only with the Visual Studio integration of NVIDIA's installer,
and without it `POLYMERFTS_USE_CUDA=AUTO` leaves CUDA out.

```bat
set CMAKE_PREFIX_PATH=%CONDA_PREFIX%
python -m pip wheel . --no-deps --wheel-dir dist -Ccmake.args=-GNinja ^
    -Ccmake.define.POLYMERFTS_USE_MKL=ON -Ccmake.define.POLYMERFTS_USE_FFTW=OFF
```

For the GPU backend, install the CUDA toolkit into the environment before building.
Its activation script selects the Visual Studio generator through
`CMAKE_GENERATOR`, which the `-G` option overrides:

```bat
conda install --override-channels -c conda-forge --freeze-installed ^
    cuda-nvcc cuda-cudart-dev libcufft-dev
```

The native build with CTest adds `-G Ninja`:

```bat
cmake -S . -B build-tests -G Ninja -DCMAKE_PREFIX_PATH=%CONDA_PREFIX% ^
    -DPOLYMERFTS_USE_MKL=ON -DPOLYMERFTS_USE_FFTW=ON -DPOLYMERFTS_WERROR=ON
cmake --build build-tests --parallel 4
ctest --test-dir build-tests --output-on-failure
```

- MSVC uses its LLVM OpenMP runtime (`/openmp:llvm`), which needs CMake 3.30+; the
  environment supplies a newer CMake.
- Ninja reads the header dependencies from the `/showIncludes` lines of `cl`, whose
  text follows the language of Visual Studio, and CMake stores that text when it
  configures a build directory. A build that runs in another language than its
  configure records no header dependencies, so objects are not rebuilt when only a
  header changes. With a Visual Studio in a language other than English, set
  `VSLANG=1033` for every configure and build, for example once with
  `setx VSLANG 1033`. A build directory configured without it keeps the other
  language's text; configure a new one.
- By default the NVIDIA driver on Windows lets CUDA allocations fall back to system
  memory ("CUDA - Sysmem Fallback Policy" in the NVIDIA Control Panel). A calculation
  larger than the GPU memory then runs slowly instead of failing, and the
  out-of-memory check of `TestCudaDeviceBuffer`, the ctest entry
  `TestCudaDeviceBufferOutOfMemory`, is skipped. The policy can be set to
  "Prefer No Sysmem Fallback".
- Checked with Visual Studio 2026 (MSVC 19.51) and CUDA 13.4 from conda-forge.

</details>

<details>
<summary>Dependencies and CMake options</summary>

### Dependencies

`environment.yml` supplies the shared dependencies. Install the selected CPU FFT
library separately, and provide the compiler outside Conda. The CUDA toolkit comes
from the system, or on Windows from conda-forge (see [Windows](#windows)).

| Dependency | Requirement |
|------------|-------------|
| Python | 3.11+; the supplied environment uses 3.15 |
| C++ compiler | C++20 with `std::source_location`, such as GCC 11+ or MSVC from Visual Studio 2022+; CUDA also requires a compatible host compiler |
| CMake | 3.18+ for CPU-only builds; 3.25.2+ for CUDA |
| spglib | 2.x; included in the environment |
| LAPACKE | Included in the environment; manual installs can use `liblapacke-dev` or `LAPACKE_ROOT` |
| MKL / FFTW | Install either CPU FFT library using step 2 |
| CUDA toolkit and driver | Optional; CUDA 12.2+ and a compatible driver |
| CuPy | Optional; on the `cuda` platform L-FTS keeps the fields of its saddle-point search on the GPU |

### CMake Options

Pass wheel build options as `-Ccmake.define.OPTION=VALUE` to `pip wheel`. The
defaults are those of a plain CMake configuration; `pyproject.toml` turns
`POLYMERFTS_BUILD_TESTS` off for wheel builds.

| Option | Default | Purpose |
|--------|---------|---------|
| `POLYMERFTS_USE_MKL` | OFF | MKL CPU backend |
| `POLYMERFTS_USE_FFTW` | OFF | FFTW CPU backend (GPL) |
| `POLYMERFTS_USE_CUDA` | AUTO | Detect CUDA; `ON` requires it, `OFF` disables it |
| `POLYMERFTS_CUDA_ARCHITECTURES` | empty | Semicolon-separated GPU capabilities; empty selects defaults for the toolkit |
| `POLYMERFTS_BUILD_TESTS` | ON (OFF in wheel builds) | Build tests |
| `POLYMERFTS_INSTALL_PYTHON` | ON | Install the Python package |
| `POLYMERFTS_WERROR` | OFF | Treat host C++ warnings as errors |
| `POLYMERFTS_INSTALL_HEADERS` | OFF | Install the experimental downstream C++ interface |

CMake defaults to a Release build. For the full configuration, see
[CMakeLists.txt](../../CMakeLists.txt).

Outside MSVC the host C++ sources are compiled with `-ffp-contract=off`: the
compiler does not fuse `a*b + c` into one multiply-add. Full- and reduced-memory
computations add the same terms in different groupings and agree bit for bit
only when every product is rounded on its own. This matters when the target has
FMA instructions (`-march=x86-64-v3`, `-march=native`, or a compiler whose default
target has them); plain x86-64 has none. MKL, FFTW and the nvcc-compiled `.cu`
files are not affected, and MSVC's default `/fp:precise` does not contract. A
floating-point model given in `CMAKE_CXX_FLAGS` or the flags of the build type
(`-ffp-model`, `-fp-model`, `-ffp-contract`, `-ffast-math`, `-Ofast`) is kept instead, with a
configuration message; full and reduced memory may then differ in the last bits.

</details>

<details>
<summary>Keeping several versions side by side</summary>

### Keeping Several Versions Side by Side

Keep the wheel built in step 2 and install each version into its own virtual
environment. Replace the version below with that checkout's version:

```bash
python -m venv --system-site-packages /path/to/venvs/polymerfts-0.11.0
/path/to/venvs/polymerfts-0.11.0/bin/python -m pip install --no-deps --force-reinstall \
    dist/polymerfts-0.11.0-*.whl
source /path/to/venvs/polymerfts-0.11.0/bin/activate
```

Keep the Conda environment available: `--system-site-packages` shares its
dependencies. A checkout without a `pyproject.toml` has no wheel build; install it as the
README.md of that checkout describes.

</details>

<details>
<summary>Threads</summary>

### Threads

`import polymerfts` sets `OMP_NUM_THREADS=1` and `OMP_STACKSIZE=1G` unless they are
already set, before its native module or NumPy loads; values set in the shell, or in the
script before the import, take precedence. `OMP_NUM_THREADS` is the number of propagators
computed at the same time ([Quick Start](QuickStart.md#multi-threading-settings)).
NumPy's OpenBLAS also takes its thread count from `OMP_NUM_THREADS`, and its idle threads
can slow down the threads of polymerfts: set `OPENBLAS_NUM_THREADS=1` before importing
NumPy when callbacks or analysis in the same process use BLAS (`np.matmul`, `np.linalg`).

</details>

## Testing

| Check | Command |
|-------|---------|
| Installed wheel | `python tests/TestPropagatorAnalytic.py` |
| Native regression suite | `ctest --test-dir build-tests --output-on-failure` |

The native build below stages its package in `build-tests/python` for CTest.
Available tests depend on the enabled backends. In a build with the CUDA backend,
the tests with a CUDA part fail when no GPU is visible.
See [Numerical Validation](../validation/NumericalValidation.md) for coverage.

<details>
<summary>Development: test MKL and FFTW together</summary>

CPU CI enables both backends in one job, including their agreement checks.
To use the same configuration locally:

```bash
conda install --override-channels -c conda-forge --freeze-installed mkl-devel=2026.1.0 fftw=3.3.11
cmake -S . -B build-tests -DCMAKE_PREFIX_PATH="$CONDA_PREFIX" \
    -DPOLYMERFTS_USE_MKL=ON -DPOLYMERFTS_USE_FFTW=ON \
    -DPOLYMERFTS_USE_CUDA=OFF -DPOLYMERFTS_WERROR=ON
cmake --build build-tests --parallel 4
ctest --test-dir build-tests --output-on-failure
```

</details>

## Troubleshooting

### CUDA Not Detected

Put CUDA 12.2+ `nvcc` on PATH and rebuild the wheel. The configure warning beginning
`Building without the GPU backend:` explains why CUDA was disabled. Use
`-Ccmake.define.POLYMERFTS_USE_CUDA=ON` to make this a configuration error.

### CUDA Toolkit Too Old

Select a CUDA 12.2+ toolkit and rebuild the wheel; CUDA builds also need CMake 3.25.2+.
The build links the cuFFT library belonging to the selected toolkit.

### nvcc Rejects the Host Compiler

Choose a compatible compiler with `-Ccmake.define.CMAKE_CUDA_HOST_COMPILER=/path/to/g++`.
For example, nvcc 12.2 rejects GCC 13, while nvcc 12.4 accepts it. Compiler errors
are recorded in the wheel build directory's `CMakeFiles/CMakeConfigureLog.yaml`.

### Unsupported GPU Architecture

Add `-Ccmake.define.POLYMERFTS_CUDA_ARCHITECTURES="80;86"` to the wheel command,
using capabilities supported by your toolkit and GPU. When changing toolkits,
use a fresh build directory with `-Cbuild-dir=build/wheel-new-toolkit`.

### Segmentation Fault

If the failure is caused by insufficient stack space, increase the limits:

```bash
ulimit -s unlimited
export OMP_STACKSIZE=1G
```

## GPL License Warning (FFTW)

FFTW3 is licensed under the GNU General Public License (GPL). Distributing binaries
compiled with `POLYMERFTS_USE_FFTW=ON` requires compliance with its GPL terms,
including corresponding source and license notices. Internal/personal use does
not require publishing your code. See the [FFTW FAQ](https://www.fftw.org/faq/section1.html).

## Uninstallation

```bash
python -m pip uninstall polymerfts
```

This removes the Python package while keeping the Conda environment and its
dependencies. pip keeps no record of the files that `cmake --install` copies
(`POLYMERFTS_INSTALL_PYTHON`, on by default, into the site-packages of the Python that
CMake found): remove them with the `install_manifest.txt` of the build directory, or
use a fresh environment, and install wheels into an environment without them.
