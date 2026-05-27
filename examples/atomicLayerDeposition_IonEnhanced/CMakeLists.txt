project(atomicLayerDeposition_IonEnhanced LANGUAGES CXX)

viennaps_add_example(${PROJECT_NAME} "${PROJECT_NAME}.cpp")

configure_file(config_IonEnhanced.txt ${CMAKE_CURRENT_BINARY_DIR}/config_IonEnhanced.txt COPYONLY)
