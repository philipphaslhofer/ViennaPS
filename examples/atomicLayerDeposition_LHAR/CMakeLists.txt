project(atomicLayerDeposition_LHAR LANGUAGES CXX)

viennaps_add_example(${PROJECT_NAME} "${PROJECT_NAME}.cpp")

configure_file(config_LHAR.txt ${CMAKE_CURRENT_BINARY_DIR}/config_LHAR.txt COPYONLY)
