project(atomicLayerDeposition_VHAR LANGUAGES CXX)

viennaps_add_example(${PROJECT_NAME} "${PROJECT_NAME}.cpp")

configure_file(config_VHAR.txt ${CMAKE_CURRENT_BINARY_DIR}/config_VHAR.txt COPYONLY)
