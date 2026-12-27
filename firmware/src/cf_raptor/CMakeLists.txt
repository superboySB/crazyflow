if(NOT PX4_PLATFORM STREQUAL "posix" OR NOT PX4_BOARD STREQUAL "px4_sitl")
    message(FATAL_ERROR "The Crazyflow bridge is a POSIX SITL test harness only")
endif()

# External modules are configured before the core. Keep the exact source
# of mc_raptor; only the policy header in this private build copy can vary.
function(embed_raptor)
    set(upstream ${PX4_SOURCE_DIR}/src/modules/mc_raptor)
    set(dest ${PX4_BINARY_DIR}/embedded)
    foreach(file mc_raptor.cpp mc_raptor.hpp)
        configure_file(${upstream}/${file} ${dest}/${file} COPYONLY)
    endforeach()
    set_property(TARGET modules__mc_raptor PROPERTY SOURCES
        ${EXTERNAL_MODULES_LOCATION}/src/cf_raptor/embedded.cpp)
    if(CF_CUSTOM_HEADER)
        target_compile_definitions(modules__mc_raptor PRIVATE CF_CUSTOM_HEADER)
    endif()
    target_include_directories(modules__mc_raptor PRIVATE ${dest} ${upstream})
    target_compile_definitions(modules__mc_raptor PRIVATE MC_RAPTOR_EMBED_POLICY)
endfunction()
cmake_language(DEFER DIRECTORY ${PX4_SOURCE_DIR} CALL embed_raptor)

px4_add_module(
    MODULE modules__cf_raptor
    MAIN cf_raptor
    STACK_MAIN 32768
    SRCS bridge.cpp
    EXTERNAL
)
target_compile_features(modules__cf_raptor PRIVATE cxx_std_17)
