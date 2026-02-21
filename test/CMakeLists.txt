set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

include_directories(${PROJECT_SOURCE_DIR}/include)

include_directories(../../CppHilbert/Library/source/)
include_directories(${EIGEN3_INCLUDE_DIR})



add_executable(parametricbem2d_tests tests.cpp)
#add_executable(convergence convergence_test.cpp)
# add_executable(convergence_panels convergence_test_panels.cpp)
add_executable(loog logweight.cpp)

target_link_libraries(parametricbem2d_tests
    parametrizations
    GTest::gtest 
    GTest::gtest_main
    adj_double_layer
    hypersingular
    single_layer
    double_layer
    quadrature
)
# target_link_libraries(convergence
#     parametrizations
#     GTest::gtest 
#     GTest::gtest_main
#     adj_double_layer
#     hypersingular
#     single_layer
#     double_layer
#     quadrature
# )

# target_link_libraries(convergence_panels 
#     parametrizations 
#     GTest::gtest 
#     GTest::gtest_main
#     adj_double_layer 
#     hypersingular 
#     single_layer 
#     double_layer 
#     quadrature 
# )

target_link_libraries(loog 
    parametrizations 
    GTest::gtest 
    GTest::gtest_main
    adj_double_layer 
    hypersingular 
    single_layer 
    double_layer 
    quadrature 
)
