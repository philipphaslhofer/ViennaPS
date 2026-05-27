project(inhibitorALD_trench LANGUAGES CXX)

viennaps_add_example(${PROJECT_NAME} "${PROJECT_NAME}.cpp")

if(VIENNAPS_USE_GPU)
  target_compile_definitions(${PROJECT_NAME} PRIVATE USE_GPU)
endif()

configure_file(config.txt ${CMAKE_CURRENT_BINARY_DIR}/config.txt COPYONLY)
