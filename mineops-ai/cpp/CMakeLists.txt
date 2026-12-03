cmake_minimum_required(VERSION 3.16)
project(mineops_cpp LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
add_compile_options(-Wall -Wextra -Wpedantic)

add_library(mineops_core
  src/faults.cpp src/haul_truck.cpp src/controller.cpp src/simulation.cpp src/decision_engine.cpp)
target_include_directories(mineops_core PUBLIC include)

add_executable(twin_cli src/twin_cli.cpp)
target_link_libraries(twin_cli PRIVATE mineops_core)
target_include_directories(twin_cli PRIVATE third_party)

add_executable(decision_cli src/decision_cli.cpp)
target_link_libraries(decision_cli PRIVATE mineops_core)
target_include_directories(decision_cli PRIVATE third_party)

enable_testing()
add_executable(mineops_tests tests/test_main.cpp)
target_link_libraries(mineops_tests PRIVATE mineops_core)
add_test(NAME mineops_tests COMMAND mineops_tests)
