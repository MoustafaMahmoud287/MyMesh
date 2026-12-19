cmake_minimum_required(VERSION 3.24)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native)
endif()

project(MyMesh LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

find_package(CUDAToolkit REQUIRED)

add_library(MyMesh STATIC
    "src/MyMesh/Core/mesh.cpp"
    "src/MyMesh/Core/VertexCirculator.cpp"
    "src/MyMesh/Core/VertexToFaceCirculator.cpp"
    "src/MyMesh/Core/Circulators/FaceCirculator.cpp"
    "src/MyMesh/Core/Circulators/FaceToHalfEdgeCirculator.cpp"
    "src/MyMesh/Core/Circulators/FaceToVertexCirculator.cpp"
    "src/MyMesh/Core/Circulators/HalfEdgeCirculator.cpp"
    "src/MyMesh/Hardware/HardwareProfiler.cpp"
    "src/MyMesh/Math/DiscreteGeometryBuilder.cpp"
    "src/MyMesh/Math/GeometryMath.cpp"
    "src/MyMesh/Math/Core/ComputeEngine.cpp"
    "src/MyMesh/Math/CPU/CPUBasicMathSolver.cpp"
    "src/MyMesh/Math/CPU/CPUTopologyCache.cpp"
    "src/MyMesh/Math/GPU/GPUBasicMathSolver.cu"
    "src/MyMesh/Math/GPU/GPUMemoryManager.cu"
)

add_library(MyMesh::MyMesh ALIAS MyMesh)

target_include_directories(MyMesh
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/third_party/eigen>
)

target_link_libraries(MyMesh
    PUBLIC
        CUDA::cudart
        CUDA::cusparse
)

target_compile_features(MyMesh PUBLIC cxx_std_17)

set_target_properties(MyMesh PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
)

include(CTest)
option(MYMESH_BUILD_TESTS "Build MyMesh unit and stress tests" ON)

if(MYMESH_BUILD_TESTS)
    add_subdirectory(tests)
endif()
