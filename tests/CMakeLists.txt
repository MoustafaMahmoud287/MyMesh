function(mymesh_add_test TARGET_NAME SOURCE_FILE)
    add_executable(${TARGET_NAME} "${SOURCE_FILE}")
    target_link_libraries(${TARGET_NAME} PRIVATE MyMesh::MyMesh)
    add_test(NAME ${TARGET_NAME} COMMAND ${TARGET_NAME})
endfunction()

mymesh_add_test(testing_example     "Units/testing_example.cpp")
mymesh_add_test(cpu_solver_test     "Units/cpu_solver_test.cpp")
mymesh_add_test(gpu_solver_test     "Units/gpu_solver_test.cpp")
mymesh_add_test(compute_engine_test "Units/compute_engine_test.cpp")
mymesh_add_test(profiler_test       "Units/profiler_test.cpp")

# Stress test runs an infinite fuzz loop, so build it as an executable without registering it in CTest.
add_executable(cpu_vs_gpu_test "Stress/cpu_vs_gpu_test.cpp")
target_link_libraries(cpu_vs_gpu_test PRIVATE MyMesh::MyMesh)
