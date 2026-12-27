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

file(REMOVE "${CHECKPOINT}")
message(STATUS "QUEEN exact resume integration test passed")
