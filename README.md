# MyMesh

**MyMesh** is a C++17 / CUDA library for 3D mesh processing and sparse geometric computation. Built around a half-edge mesh representation, it pairs topological queries with a CPU/GPU compute engine powered by **Eigen** and **CUDA / cuSPARSE**.

## Current Modules

- **Core (`include/MyMesh/Core`, `src/MyMesh/Core`)**
  - Half-edge mesh data structure (`mesh.h`, `mesh.tpp`, `MeshInternals.h`)
  - Base types: handles, points, and utilities
  - Circulators (vertex, face, half-edge, vertex-to-face, face-to-half-edge, face-to-vertex)
  - Global iterators and mesh properties
- **Hardware (`include/MyMesh/Hardware`, `src/MyMesh/Hardware`)**
  - `HardwareProfiler` for hardware profiling and routing decisions
- **Math & Compute Engine (`include/MyMesh/Math`, `src/MyMesh/Math`)**
  - `ComputeEngine` coordinating CPU and GPU execution
  - CPU backend: `CPUBasicMathSolver` (Eigen) and `CPUTopologyCache`
  - GPU backend: `GPUBasicMathSolver` and `GPUMemoryManager` (`CudaMemoryArena`) using CUDA and cuSPARSE
  - Geometry utilities: `DiscreteGeometryBuilder` and `GeometryMath`
- **Tests (`tests/`)**
  - Unit tests: `testing_example`, `cpu_solver_test`, `gpu_solver_test`, `compute_engine_test`, `profiler_test`
  - Stress test: `cpu_vs_gpu_test`

## Project Structure

```text
MyMesh/
├── include/MyMesh/        # Public headers and .tpp template implementations
├── src/MyMesh/            # C++ and CUDA library sources
├── tests/
│   ├── Units/             # Unit tests registered with CTest
│   └── Stress/            # CPU vs GPU fuzz stress test
├── third_party/eigen/     # Vendored Eigen headers
├── CMakeLists.txt
└── tests/CMakeLists.txt
```

## Prerequisites

- **C++17** compatible compiler (e.g., MSVC / Visual Studio 2022)
- **CMake** 3.24 or newer
- **CUDA Toolkit** (with `cudart` and `cusparse`)
- **Eigen** (included under `third_party/eigen`)

## Building with CMake

From the repository root:

```powershell
cmake -S . -B build
cmake --build build --config Debug
```

Use `--config Release` for a release build (recommended before running the stress test).

To build the library without tests:

```powershell
cmake -S . -B build -DMYMESH_BUILD_TESTS=OFF
cmake --build build --config Release
```

## Running Tests

Run all unit tests with CTest:

```powershell
ctest --test-dir build -C Debug --output-on-failure
```

To run a single unit test directly:

```powershell
.\build\tests\Debug\compute_engine_test.exe
```

`cpu_vs_gpu_test` runs an infinite fuzz loop, so it is not registered with CTest. Run it manually and stop with `Ctrl+C`:

```powershell
.\build\tests\Debug\cpu_vs_gpu_test.exe
```
