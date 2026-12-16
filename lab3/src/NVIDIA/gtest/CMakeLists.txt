add_executable(test_matmul matmul.cu)
target_link_libraries(test_matmul PRIVATE lab3_gpu GTest::gtest_main)
# Tests run only when requested, never during configure/build.
foreach(stage IN ITEMS Reference Naive Tiled Registers)
  add_test(NAME ${stage} COMMAND test_matmul "--gtest_filter=*${stage}*")
  set_tests_properties(${stage} PROPERTIES TIMEOUT 180 LABELS "gpu;${stage}"
    ENVIRONMENT "OPENBLAS_NUM_THREADS=1;OMP_NUM_THREADS=1;MKL_NUM_THREADS=1")
endforeach()
if(LAB3_ENABLE_WMMA)
  add_test(NAME TensorCore COMMAND test_matmul "--gtest_filter=Optional.*")
  set_tests_properties(TensorCore PROPERTIES TIMEOUT 180 LABELS "gpu;optional"
    ENVIRONMENT "OPENBLAS_NUM_THREADS=1;OMP_NUM_THREADS=1;MKL_NUM_THREADS=1")
endif()
