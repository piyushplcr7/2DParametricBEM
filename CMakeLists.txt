cmake_minimum_required( VERSION 3.5 )

project(2dparametricbem)

# Find Eigen
find_package(Eigen3 REQUIRED NO_MODULE)

if(NOT EIGEN3_INCLUDE_DIR)
  message(FATAL_ERROR "Eigen not found. Please install it using sudo apt-get install libeigen3-dev (Debian).")
endif()

include(FetchContent)

FetchContent_Declare(
  googletest
  URL https://github.com/google/googletest/archive/refs/tags/v1.14.0.zip
)

FetchContent_MakeAvailable(googletest)

#include(GoogleTest)
#gtest_discover_tests(my_tests)

set(DIRECTORIES src test examples doxygen)
foreach(directory ${DIRECTORIES})
	add_subdirectory(${directory})
endforeach(directory)

