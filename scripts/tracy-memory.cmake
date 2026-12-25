# Reuse the checkout and TracyServer built by csvexport without editing upstream.
function(add_memory_reader)
    add_executable(tracy-memory "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/tracy-memory.cpp")
    target_link_libraries(tracy-memory PRIVATE TracyServer)
endfunction()
cmake_language(DEFER CALL add_memory_reader)
