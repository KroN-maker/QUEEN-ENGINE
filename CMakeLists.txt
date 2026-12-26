cmake_minimum_required(VERSION 3.22)
project(queen_engine VERSION 1.6.0 LANGUAGES CXX)

option(QUEEN_BUILD_TESTS "Build QUEEN tests" ON)

add_library(queen_core
    src/core/engine.cpp
    src/learning/feedback_memory.cpp
    src/neural/bigram_model.cpp
    src/neural/model.cpp
    src/tokenizer/byte_tokenizer.cpp
)
target_include_directories(queen_core PUBLIC include)
target_compile_features(queen_core PUBLIC cxx_std_20)
set_target_properties(queen_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

if(QUEEN_BUILD_TESTS)
    enable_testing()
    add_executable(queen_smoke_test tests/smoke_test.cpp)
    target_link_libraries(queen_smoke_test PRIVATE queen_core)
    add_test(NAME queen_smoke_test COMMAND queen_smoke_test)

    add_executable(queen_feedback_memory_test tests/feedback_memory_test.cpp)
    target_link_libraries(queen_feedback_memory_test PRIVATE queen_core)
    add_test(NAME queen_feedback_memory_test COMMAND queen_feedback_memory_test)

    add_executable(queen_bigram_training_test tests/bigram_training_test.cpp)
    target_link_libraries(queen_bigram_training_test PRIVATE queen_core)
    add_test(NAME queen_bigram_training_test COMMAND queen_bigram_training_test)
endif()
