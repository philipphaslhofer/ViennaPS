project(atomicLayerDeposition_Hole LANGUAGES CXX)

viennaps_add_example(${PROJECT_NAME} "${PROJECT_NAME}.cpp")

configure_file(config_Hole.txt ${CMAKE_CURRENT_BINARY_DIR}/config_Hole.txt COPYONLY)
