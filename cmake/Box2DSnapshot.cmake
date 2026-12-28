# Box2D 3.2.0 restores empty arrays with null storage. Guard the zero-length
# operations before invoking C library functions that require valid pointers.
function(merge_sim_fix_box2d_snapshot)
    set(original "${box2d_SOURCE_DIR}/src/snapshot.c")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${original}")
    file(READ "${original}" contents)

    set(read_call "memcpy( dst, r->data + r->cursor, n );")
    if(NOT contents MATCHES "memcpy\\( dst, r->data")
        message(FATAL_ERROR "Box2D snapshot reader has changed")
    endif()
    string(REPLACE "${read_call}" "if ( n > 0 ) { ${read_call} }" contents "${contents}")
    foreach(array IN ITEMS "chainShapes;chainCount;b2ChainShape"
                           "sensors;sensorCount;b2Sensor"
                           "islands;islandCount;b2Island")
        list(GET array 0 name)
        list(GET array 1 count)
        list(GET array 2 type)
        set(clear "memset( world->${name}.data, 0, ${count} * sizeof( ${type} ) );")
        string(FIND "${contents}" "${clear}" offset)
        if(offset EQUAL -1)
            message(FATAL_ERROR "Box2D snapshot array ${name} has changed")
        endif()
        string(REPLACE "${clear}" "if ( ${count} > 0 ) { ${clear} }" contents "${contents}")
    endforeach()

    set(generated "${CMAKE_CURRENT_BINARY_DIR}/box2d_snapshot.c")
    file(GENERATE OUTPUT "${generated}" CONTENT "${contents}")
    get_target_property(sources box2d SOURCES)
    list(REMOVE_ITEM sources snapshot.c)
    set_property(TARGET box2d PROPERTY SOURCES "${sources}")
    target_sources(box2d PRIVATE "${generated}")
endfunction()
