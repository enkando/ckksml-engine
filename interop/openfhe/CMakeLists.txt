cmake_minimum_required(VERSION 3.20)
project(ckksml-engine-openfhe CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
find_package(OpenFHE 1.6 REQUIRED)

add_executable(openfhe main.cpp)
# OpenFHE_CXX_FLAGS has definitions that its headers need
string(APPEND CMAKE_CXX_FLAGS " ${OpenFHE_CXX_FLAGS}")
target_include_directories(openfhe SYSTEM PRIVATE ${OpenFHE_INCLUDE} ${OpenFHE_INCLUDE}/third-party/include
  ${OpenFHE_INCLUDE}/core ${OpenFHE_INCLUDE}/pke ${OpenFHE_INCLUDE}/binfhe)
target_link_directories(openfhe PRIVATE ${OpenFHE_LIBDIR})
target_link_libraries(openfhe PRIVATE ${OpenFHE_SHARED_LIBRARIES})
target_compile_options(openfhe PRIVATE -Wall -Wextra)
set_target_properties(openfhe PROPERTIES BUILD_RPATH ${OpenFHE_LIBDIR})
