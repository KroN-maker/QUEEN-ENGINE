cmake_minimum_required(VERSION 3.22.1)
project(kronix_android LANGUAGES CXX)

get_filename_component(QUEEN_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../../../.." ABSOLUTE)

add_library(queen_core STATIC
    ${QUEEN_ROOT}/src/core/engine.cpp
    ${QUEEN_ROOT}/src/learning/feedback_memory.cpp
    ${QUEEN_ROOT}/src/neural/bigram_model.cpp
    ${QUEEN_ROOT}/src/neural/cross_entropy.cpp
    ${QUEEN_ROOT}/src/neural/tied_projection.cpp
    ${QUEEN_ROOT}/src/neural/rms_norm.cpp
    ${QUEEN_ROOT}/src/neural/linear.cpp
    ${QUEEN_ROOT}/src/neural/swiglu.cpp
    ${QUEEN_ROOT}/src/neural/residual.cpp
    ${QUEEN_ROOT}/src/neural/feed_forward_block.cpp
    ${QUEEN_ROOT}/src/neural/attention_block.cpp
    ${QUEEN_ROOT}/src/neural/transformer_layer_block.cpp
    ${QUEEN_ROOT}/src/neural/model.cpp
    ${QUEEN_ROOT}/src/neural/sampling.cpp
    ${QUEEN_ROOT}/src/tokenizer/byte_tokenizer.cpp
    ${QUEEN_ROOT}/src/tokenizer/bpe_tokenizer.cpp
)
target_include_directories(queen_core PUBLIC ${QUEEN_ROOT}/include)
target_compile_features(queen_core PUBLIC cxx_std_20)
set_target_properties(queen_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_library(kronix_jni SHARED kronix_jni.cpp)
target_compile_features(kronix_jni PRIVATE cxx_std_20)
target_link_libraries(kronix_jni PRIVATE queen_core android log)
