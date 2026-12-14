cmake_minimum_required(VERSION 3.16)

project(rgb_to_gray LANGUAGES CXX)

add_executable(rgb_gray main.cpp)
target_compile_features(rgb_gray PRIVATE cxx_std_17)
set_target_properties(rgb_gray PROPERTIES CXX_EXTENSIONS OFF)
