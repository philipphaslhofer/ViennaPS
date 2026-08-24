project(quasiAtomicLayerProcess LANGUAGES CXX)

viennaps_add_example(${PROJECT_NAME} "${PROJECT_NAME}.cpp")
# target_link_libraries(${PROJECT_NAME} PRIVATE ViennaPS)

configure_file(config.txt ${CMAKE_CURRENT_BINARY_DIR}/config.txt COPYONLY)

