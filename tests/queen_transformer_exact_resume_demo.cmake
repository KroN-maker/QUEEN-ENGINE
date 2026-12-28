if(NOT DEFINED TRAINER OR NOT DEFINED CORPUS OR NOT DEFINED CHECKPOINT)
    message(FATAL_ERROR "TRAINER, CORPUS, and CHECKPOINT are required")
endif()

file(REMOVE "${CHECKPOINT}")

execute_process(
    COMMAND "${TRAINER}" "${CORPUS}" "${CHECKPOINT}"
        1 0.001 0 0.9 0.999 0.00000001 0.01 2 1
    RESULT_VARIABLE first_result
    OUTPUT_VARIABLE first_output
    ERROR_VARIABLE first_error
)
if(NOT first_result EQUAL 0)
    message(FATAL_ERROR "First bounded training run failed:\n${first_output}\n${first_error}")
endif()
if(NOT first_output MATCHES "training_paused=true")
    message(FATAL_ERROR "First run did not pause after one optimizer update:\n${first_output}")
endif()
if(NOT first_output MATCHES "checkpoint_cursor_offset=([1-9][0-9]*)")
    message(FATAL_ERROR "First run did not persist a non-zero checkpoint cursor:\n${first_output}")
endif()

execute_process(
    COMMAND "${TRAINER}" "${CORPUS}" "${CHECKPOINT}"
        1 0.001 0 0.9 0.999 0.00000001 0.01 2 0
    RESULT_VARIABLE second_result
    OUTPUT_VARIABLE second_output
    ERROR_VARIABLE second_error
)
if(NOT second_result EQUAL 0)
    message(FATAL_ERROR "Resumed training run failed:\n${second_output}\n${second_error}")
endif()
if(NOT second_output MATCHES "exact_resume=true")
    message(FATAL_ERROR "Second run did not load exact trainer progress:\n${second_output}")
endif()
if(NOT second_output MATCHES "starting_training_step=1")
    message(FATAL_ERROR "Second run replayed the already-checkpointed batch:\n${second_output}")
endif()
if(NOT second_output MATCHES "epoch_start=1 start_offset=[1-9][0-9]*")
    message(FATAL_ERROR "Second run did not continue from the saved byte cursor:\n${second_output}")
endif()
if(NOT second_output MATCHES "training_complete=true")
    message(FATAL_ERROR "Second run did not finish the resumed epoch:\n${second_output}")
endif()

# A changed corpus must be rejected by default, but an explicit reset must
# preserve learned parameters/optimizer state and restart only the data cursor.
set(CHANGED_CORPUS "${CHECKPOINT}.changed.txt")
file(READ "${CORPUS}" original_corpus)
file(WRITE "${CHANGED_CORPUS}" "${original_corpus}\nA new curriculum example.\n")
execute_process(
    COMMAND "${TRAINER}" "${CHANGED_CORPUS}" "${CHECKPOINT}"
        1 0.001 0 0.9 0.999 0.00000001 0.01 2 0
    RESULT_VARIABLE rejected_result
    OUTPUT_VARIABLE rejected_output
    ERROR_VARIABLE rejected_error
)
if(rejected_result EQUAL 0 OR NOT "${rejected_error}" MATCHES "corpus content or train/validation split changed")
    message(FATAL_ERROR "Changed corpus was not rejected by default:\n${rejected_output}\n${rejected_error}")
endif()

execute_process(
    COMMAND "${TRAINER}" "${CHANGED_CORPUS}" "${CHECKPOINT}"
        1 0.001 0 0.9 0.999 0.00000001 0.01 2 0 true
    RESULT_VARIABLE reset_result
    OUTPUT_VARIABLE reset_output
    ERROR_VARIABLE reset_error
)
if(NOT reset_result EQUAL 0)
    message(FATAL_ERROR "Explicit changed-corpus fine-tuning failed:\n${reset_output}\n${reset_error}")
endif()
if(NOT reset_output MATCHES "cursor_reset_for_new_corpus=true")
    message(FATAL_ERROR "Changed-corpus run did not report cursor reset:\n${reset_output}")
endif()
if(NOT reset_output MATCHES "training_complete=true")
    message(FATAL_ERROR "Changed-corpus fine-tuning did not complete:\n${reset_output}")
endif()

file(REMOVE "${CHECKPOINT}" "${CHANGED_CORPUS}")
message(STATUS "QUEEN exact resume integration test passed")
