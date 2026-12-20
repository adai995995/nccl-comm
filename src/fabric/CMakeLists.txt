# Fabric sources
set(FABRIC_SOURCES
    ${CMAKE_CURRENT_SOURCE_DIR}/buffer_manager.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/buffer_plan.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/channel_slab.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/comm_registry.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/resource_registry.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/device_fabric.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/ownership.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/fabric_atlas.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/group_compiler.cc
)

set(FABRIC_SOURCES ${FABRIC_SOURCES} PARENT_SCOPE)
