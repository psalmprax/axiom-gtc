cmake_minimum_required(VERSION 3.16)
project(nexus_qec_r6 LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
add_executable(sparse_fused sparse_fused.cpp)
add_executable(joint_posterior joint_posterior.cpp)
add_executable(terminal_norm terminal_norm.cpp)
add_library(block_transfer SHARED block_transfer.cpp)
set_target_properties(block_transfer PROPERTIES PREFIX "")
foreach(kernel block_transfer terminal_norm)
    target_link_libraries(${kernel} PRIVATE gmpxx gmp)
    target_compile_options(${kernel} PRIVATE -UNDEBUG)
endforeach()
enable_testing()
find_package(Python3 REQUIRED COMPONENTS Interpreter)
add_test(NAME posterior_mass COMMAND ${Python3_EXECUTABLE}
  ${CMAKE_CURRENT_SOURCE_DIR}/check_posterior.py ${CMAKE_CURRENT_BINARY_DIR})
add_test(NAME terminal_transfer_small_tree COMMAND ${Python3_EXECUTABLE}
  ${CMAKE_CURRENT_SOURCE_DIR}/check_transfer.py $<TARGET_FILE:block_transfer>
  $<TARGET_FILE:terminal_norm>)
add_test(NAME terminal_partition_optional_audit COMMAND ${Python3_EXECUTABLE}
  ${CMAKE_CURRENT_SOURCE_DIR}/check_partition_audit.py $<TARGET_FILE:terminal_norm>)
