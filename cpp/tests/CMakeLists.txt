add_executable(ekv_tests
  main.cpp
  test_smoke.cpp
  test_ode.cpp
  test_capacitance.cpp
  test_rodas.cpp
  test_simd_exp.cpp
  test_sparse_lu.cpp
  test_btf_lu.cpp)
target_link_libraries(ekv_tests PRIVATE ekv_core)
add_test(NAME ekv_tests COMMAND ekv_tests)
