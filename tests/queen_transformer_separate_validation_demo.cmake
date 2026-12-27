if(NOT DEFINED TRAINER OR NOT DEFINED WORK_DIR)
    message(FATAL_ERROR "TRAINER and WORK_DIR are required")
endif()

file(MAKE_DIRECTORY "${WORK_DIR}")
set(TRAIN "${WORK_DIR}/train.txt")
set(VALIDATION "${WORK_DIR}/validation.txt")
set(CHECKPOINT "${WORK_DIR}/queen.ckpt")
string(REPEAT "QUEEN training corpus sentence with enough bytes for multiple context windows. " 20 TRAIN_TEXT)
file(WRITE "${TRAIN}" "${TRAIN_TEXT}")
file(WRITE "${VALIDATION}" "This is a completely separate validation corpus. It must never update model weights.\n")

execute_process(
    COMMAND "${TRAINER}" --separate "${TRAIN}" "${VALIDATION}" "${CHECKPOINT}"
        1 0.001 0 0.9 0.999 0.00000001 0.01 2 1
    RESULT_VARIABLE first_result OUTPUT_VARIABLE first_output ERROR_VARIABLE first_error)
if(NOT first_result EQUAL 0 OR NOT first_output MATCHES "training_paused=true")
    message(FATAL_ERROR "Separate-corpus training did not pause correctly:\n${first_output}\n${first_error}")
endif()
if(NOT first_output MATCHES "partition_mode=separate_files")
    message(FATAL_ERROR "Trainer did not enter separate-file mode:\n${first_output}")
endif()

execute_process(
    COMMAND "${TRAINER}" --separate "${TRAIN}" "${VALIDATION}" "${CHECKPOINT}"
        1 0.001 0 0.9 0.999 0.00000001 0.01 2 0
    RESULT_VARIABLE resume_result OUTPUT_VARIABLE resume_output ERROR_VARIABLE resume_error)
if(NOT resume_result EQUAL 0 OR NOT resume_output MATCHES "exact_resume=true")
    message(FATAL_ERROR "Separate-corpus exact resume failed:\n${resume_output}\n${resume_error}")
endif()
if(NOT resume_output MATCHES "training_complete=true")
    message(FATAL_ERROR "Resumed separate-corpus epoch did not complete:\n${resume_output}")
endif()
if(NOT resume_output MATCHES "validation_loss=[0-9.eE+-]+")
    message(FATAL_ERROR "Trainer did not report validation loss:\n${resume_output}")
endif()
if(NOT resume_output MATCHES "validation_perplexity=[0-9.eE+-]+")
    message(FATAL_ERROR "Trainer did not report byte-level validation perplexity:\n${resume_output}")
endif()
if(NOT resume_output MATCHES "train_loss_this_run=" OR resume_output MATCHES "train_loss_remaining=")
    message(FATAL_ERROR "Trainer loss label does not clearly identify resumed-run scope:\n${resume_output}")
endif()

file(APPEND "${VALIDATION}" "Changed validation data.")
execute_process(
    COMMAND "${TRAINER}" --separate "${TRAIN}" "${VALIDATION}" "${CHECKPOINT}"
        1 0.001 0 0.9 0.999 0.00000001 0.01 2 0
    RESULT_VARIABLE changed_result OUTPUT_VARIABLE changed_output ERROR_VARIABLE changed_error)
if(changed_result EQUAL 0 OR NOT "${changed_output}${changed_error}" MATCHES "corpus content")
    message(FATAL_ERROR "Resume did not reject changed validation data:\n${changed_output}\n${changed_error}")
endif()

file(REMOVE_RECURSE "${WORK_DIR}")
message(STATUS "QUEEN separate validation and exact-resume integration test passed")
