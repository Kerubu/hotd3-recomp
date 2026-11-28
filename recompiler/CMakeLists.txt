add_executable(hotd3recomp
  src/main.cpp
  src/analysis.cpp
  src/emitter.cpp
  src/lifter.cpp)
target_link_libraries(hotd3recomp PRIVATE hotd3_common Zydis)
target_compile_options(hotd3recomp PRIVATE -Wall -Wextra)
