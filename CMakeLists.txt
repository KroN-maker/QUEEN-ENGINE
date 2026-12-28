cmake_minimum_required(VERSION 3.22)
project(queen_engine VERSION 1.7.0 LANGUAGES CXX)

option(QUEEN_BUILD_TESTS "Build QUEEN tests" ON)
option(QUEEN_BUILD_TOOLS "Build QUEEN training tools" ON)

add_library(queen_core
    src/core/engine.cpp
    src/learning/feedback_memory.cpp
    src/neural/bigram_model.cpp
    src/neural/cross_entropy.cpp
    src/neural/tied_projection.cpp
    src/neural/rms_norm.cpp
    src/neural/linear.cpp
    src/neural/swiglu.cpp
    src/neural/residual.cpp
    src/neural/feed_forward_block.cpp
    src/neural/attention_block.cpp
    src/neural/transformer_layer_block.cpp
    src/neural/model.cpp
    src/neural/sampling.cpp
    src/tokenizer/byte_tokenizer.cpp
    src/tokenizer/bpe_tokenizer.cpp
)
target_include_directories(queen_core PUBLIC include)
target_compile_features(queen_core PUBLIC cxx_std_20)
set_target_properties(queen_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

if(QUEEN_BUILD_TOOLS)
    add_executable(queen_train tools/queen_train.cpp)
    target_link_libraries(queen_train PRIVATE queen_core)

    add_executable(queen_transformer_train tools/queen_transformer_train.cpp)
    target_link_libraries(queen_transformer_train PRIVATE queen_core)

    add_executable(queen_model_exam tools/queen_model_exam.cpp)
    target_link_libraries(queen_model_exam PRIVATE queen_core)

    add_executable(queen_bpe_transformer_train tools/queen_bpe_transformer_train.cpp)
    target_link_libraries(queen_bpe_transformer_train PRIVATE queen_core)

    add_executable(queen_bpe_model_exam tools/queen_bpe_model_exam.cpp)
    target_link_libraries(queen_bpe_model_exam PRIVATE queen_core)
endif()

if(QUEEN_BUILD_TESTS)
    enable_testing()
    find_package(Python3 COMPONENTS Interpreter QUIET)
    if(Python3_Interpreter_FOUND)
        add_test(NAME queen_corpus_prepare_demo
            COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/tools/prepare_corpus.py
                ${CMAKE_CURRENT_SOURCE_DIR}/data/demo_corpus.txt
                ${CMAKE_CURRENT_BINARY_DIR}/queen_clean_demo.txt
                ${CMAKE_CURRENT_BINARY_DIR}/queen_clean_demo.manifest.json)
        add_test(NAME queen_knowledge_pipeline_tests
            COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_queen_knowledge_pipeline.py)
        add_test(NAME queen_dialogue_curriculum_tests
            COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_queen_dialogue_curriculum.py)
        add_test(NAME queen_bpe_pipeline_tests
            COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_queen_bpe_pipeline.py)
        add_test(NAME queen_bpe_fixture_generate
            COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/tools/queen_bpe_pipeline.py
                --train ${CMAKE_CURRENT_SOURCE_DIR}/data/demo_transformer_corpus.txt
                --validation ${CMAKE_CURRENT_SOURCE_DIR}/data/demo_transformer_corpus.txt
                --tokenizer-out ${CMAKE_CURRENT_BINARY_DIR}/queen_bpe_fixture/tokenizer.bpe
                --train-out ${CMAKE_CURRENT_BINARY_DIR}/queen_bpe_fixture/train.qtk
                --validation-out ${CMAKE_CURRENT_BINARY_DIR}/queen_bpe_fixture/validation.qtk)
        set_tests_properties(queen_bpe_fixture_generate PROPERTIES
            FIXTURES_SETUP queen_bpe_fixture)
        add_test(NAME queen_bpe_tokenizer_integration
            COMMAND $<TARGET_FILE:queen_bpe_tokenizer_test>
                ${CMAKE_CURRENT_BINARY_DIR}/queen_bpe_fixture/tokenizer.bpe
                ${CMAKE_CURRENT_BINARY_DIR}/queen_bpe_fixture/train.qtk
                ${CMAKE_CURRENT_SOURCE_DIR}/data/demo_transformer_corpus.txt)
        set_tests_properties(queen_bpe_tokenizer_integration PROPERTIES
            FIXTURES_REQUIRED queen_bpe_fixture)
        add_test(NAME queen_bpe_train_smoke
            COMMAND $<TARGET_FILE:queen_bpe_transformer_train>
                ${CMAKE_CURRENT_BINARY_DIR}/queen_bpe_fixture/train.qtk
                ${CMAKE_CURRENT_BINARY_DIR}/queen_bpe_fixture/validation.qtk
                ${CMAKE_CURRENT_BINARY_DIR}/queen_bpe_fixture/tokenizer.bpe
                ${CMAKE_CURRENT_BINARY_DIR}/queen_bpe_fixture/queen_bpe_smoke.ckpt
                1 0.001 4 0 false)
        set_tests_properties(queen_bpe_train_smoke PROPERTIES
            FIXTURES_REQUIRED queen_bpe_fixture
            FIXTURES_SETUP queen_bpe_checkpoint)
        add_test(NAME queen_bpe_resume_smoke
            COMMAND $<TARGET_FILE:queen_bpe_transformer_train>
                ${CMAKE_CURRENT_BINARY_DIR}/queen_bpe_fixture/train.qtk
                ${CMAKE_CURRENT_BINARY_DIR}/queen_bpe_fixture/validation.qtk
                ${CMAKE_CURRENT_BINARY_DIR}/queen_bpe_fixture/tokenizer.bpe
                ${CMAKE_CURRENT_BINARY_DIR}/queen_bpe_fixture/queen_bpe_smoke.ckpt
                1 0.001 4 0 false)
        set_tests_properties(queen_bpe_resume_smoke PROPERTIES
            FIXTURES_REQUIRED queen_bpe_checkpoint
            FIXTURES_SETUP queen_bpe_checkpoint_resumed)
        add_test(NAME queen_bpe_exam_smoke
            COMMAND $<TARGET_FILE:queen_bpe_model_exam>
                ${CMAKE_CURRENT_BINARY_DIR}/queen_bpe_fixture/queen_bpe_smoke.ckpt
                ${CMAKE_CURRENT_BINARY_DIR}/queen_bpe_fixture/tokenizer.bpe)
        set_tests_properties(queen_bpe_exam_smoke PROPERTIES
            FIXTURES_REQUIRED queen_bpe_checkpoint_resumed)
    endif()
    add_executable(queen_bpe_tokenizer_test tests/bpe_tokenizer_test.cpp)
    target_link_libraries(queen_bpe_tokenizer_test PRIVATE queen_core)
    add_test(NAME queen_bpe_tokenizer_test COMMAND queen_bpe_tokenizer_test)

    add_executable(queen_smoke_test tests/smoke_test.cpp)
    target_link_libraries(queen_smoke_test PRIVATE queen_core)
    add_test(NAME queen_smoke_test COMMAND queen_smoke_test)

    add_executable(queen_feedback_memory_test tests/feedback_memory_test.cpp)
    target_link_libraries(queen_feedback_memory_test PRIVATE queen_core)
    add_test(NAME queen_feedback_memory_test COMMAND queen_feedback_memory_test)

    add_executable(queen_cross_entropy_gradient_test tests/cross_entropy_gradient_test.cpp)
    target_link_libraries(queen_cross_entropy_gradient_test PRIVATE queen_core)
    add_test(NAME queen_cross_entropy_gradient_test COMMAND queen_cross_entropy_gradient_test)

    add_executable(queen_tied_projection_gradient_test tests/tied_projection_gradient_test.cpp)
    target_link_libraries(queen_tied_projection_gradient_test PRIVATE queen_core)
    add_test(NAME queen_tied_projection_gradient_test COMMAND queen_tied_projection_gradient_test)

    add_executable(queen_rms_norm_gradient_test tests/rms_norm_gradient_test.cpp)
    target_link_libraries(queen_rms_norm_gradient_test PRIVATE queen_core)
    add_test(NAME queen_rms_norm_gradient_test COMMAND queen_rms_norm_gradient_test)

    add_executable(queen_linear_gradient_test tests/linear_gradient_test.cpp)
    target_link_libraries(queen_linear_gradient_test PRIVATE queen_core)
    add_test(NAME queen_linear_gradient_test COMMAND queen_linear_gradient_test)

    add_executable(queen_swiglu_gradient_test tests/swiglu_gradient_test.cpp)
    target_link_libraries(queen_swiglu_gradient_test PRIVATE queen_core)
    add_test(NAME queen_swiglu_gradient_test COMMAND queen_swiglu_gradient_test)

    add_executable(queen_residual_gradient_test tests/residual_gradient_test.cpp)
    target_link_libraries(queen_residual_gradient_test PRIVATE queen_core)
    add_test(NAME queen_residual_gradient_test COMMAND queen_residual_gradient_test)

    add_executable(queen_feed_forward_block_gradient_test tests/feed_forward_block_gradient_test.cpp)
    target_link_libraries(queen_feed_forward_block_gradient_test PRIVATE queen_core)
    add_test(NAME queen_feed_forward_block_gradient_test COMMAND queen_feed_forward_block_gradient_test)

    add_executable(queen_attention_block_gradient_test tests/attention_block_gradient_test.cpp)
    target_link_libraries(queen_attention_block_gradient_test PRIVATE queen_core)
    add_test(NAME queen_attention_block_gradient_test COMMAND queen_attention_block_gradient_test)

    add_executable(queen_transformer_layer_block_gradient_test tests/transformer_layer_block_gradient_test.cpp)
    target_link_libraries(queen_transformer_layer_block_gradient_test PRIVATE queen_core)
    add_test(NAME queen_transformer_layer_block_gradient_test COMMAND queen_transformer_layer_block_gradient_test)

    add_executable(queen_model_training_test tests/model_training_test.cpp)
    target_link_libraries(queen_model_training_test PRIVATE queen_core)
    add_test(NAME queen_model_training_test COMMAND queen_model_training_test)

    add_executable(queen_model_checkpoint_test tests/model_checkpoint_test.cpp)
    target_link_libraries(queen_model_checkpoint_test PRIVATE queen_core)
    add_test(NAME queen_model_checkpoint_test COMMAND queen_model_checkpoint_test)

    add_executable(queen_model_adamw_test tests/model_adamw_test.cpp)
    target_link_libraries(queen_model_adamw_test PRIVATE queen_core)
    add_test(NAME queen_model_adamw_test COMMAND queen_model_adamw_test)

    add_executable(queen_model_minibatch_test tests/model_minibatch_test.cpp)
    target_link_libraries(queen_model_minibatch_test PRIVATE queen_core)
    add_test(NAME queen_model_minibatch_test COMMAND queen_model_minibatch_test)

    add_executable(queen_bigram_training_test tests/bigram_training_test.cpp)
    target_link_libraries(queen_bigram_training_test PRIVATE queen_core)
    add_test(NAME queen_bigram_training_test COMMAND queen_bigram_training_test)

    add_executable(queen_sampling_test tests/sampling_test.cpp)
    target_link_libraries(queen_sampling_test PRIVATE queen_core)
    add_test(NAME queen_sampling_test COMMAND queen_sampling_test)

    if(QUEEN_BUILD_TOOLS)
        add_test(NAME queen_train_demo
            COMMAND queen_train
                ${CMAKE_CURRENT_SOURCE_DIR}/data/demo_corpus.txt
                ${CMAKE_CURRENT_BINARY_DIR}/queen_demo.ckpt
                4 0.1)

        add_test(NAME queen_transformer_train_demo
            COMMAND queen_transformer_train
                ${CMAKE_CURRENT_SOURCE_DIR}/data/demo_transformer_corpus.txt
                ${CMAKE_CURRENT_BINARY_DIR}/queen_transformer_demo.ckpt
                1 0.001 2 0.9 0.999 0.00000001 0.01 2)
        add_test(NAME queen_transformer_train_resume_demo
            COMMAND queen_transformer_train
                ${CMAKE_CURRENT_SOURCE_DIR}/data/demo_transformer_corpus.txt
                ${CMAKE_CURRENT_BINARY_DIR}/queen_transformer_demo.ckpt
                1 0.001 2 0.9 0.999 0.00000001 0.01 2)
        set_tests_properties(queen_transformer_train_resume_demo PROPERTIES
            DEPENDS queen_transformer_train_demo)

        add_test(NAME queen_transformer_exact_resume_demo
            COMMAND ${CMAKE_COMMAND}
                -DTRAINER=$<TARGET_FILE:queen_transformer_train>
                -DCORPUS=${CMAKE_CURRENT_SOURCE_DIR}/data/demo_transformer_corpus.txt
                -DCHECKPOINT=${CMAKE_CURRENT_BINARY_DIR}/queen_exact_resume_demo.ckpt
                -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/queen_transformer_exact_resume_demo.cmake)
        add_test(NAME queen_transformer_separate_validation_demo
            COMMAND ${CMAKE_COMMAND}
                -DTRAINER=$<TARGET_FILE:queen_transformer_train>
                -DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/queen_separate_validation_demo
                -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/queen_transformer_separate_validation_demo.cmake)
    endif()
endif()
