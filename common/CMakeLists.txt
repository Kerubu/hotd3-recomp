add_library(hotd3_common STATIC xbe.cpp)
target_include_directories(hotd3_common PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(hotd3_common PRIVATE -Wall -Wextra)
