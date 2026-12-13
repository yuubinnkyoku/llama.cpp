set(TARGET oasis)
add_library(${TARGET} STATIC oasis-model.cpp oasis-dit.cpp oasis-vae.cpp oasis-profile.cpp)
target_link_libraries(${TARGET} PUBLIC ggml ${CMAKE_THREAD_LIBS_INIT})
# the op profile walks the graph nodes, which ggml keeps in an internal header
target_include_directories(${TARGET} PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
target_compile_features(${TARGET} PUBLIC cxx_std_17)

set(TARGET llama-oasis)
add_executable(${TARGET} oasis-cli.cpp)
install(TARGETS ${TARGET} RUNTIME)
target_link_libraries(${TARGET} PRIVATE oasis)
target_compile_features(${TARGET} PRIVATE cxx_std_17)
