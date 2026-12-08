cmake_minimum_required(VERSION 3.26)
project(ramen_4_deep LANGUAGES C CXX)

# If not defined externally, auto-detect
if(NOT DEFINED RAMEN_4_DEEP_BUILD_METAL)
  if(APPLE AND CMAKE_SYSTEM_PROCESSOR MATCHES "arm64")
    message(STATUS "Apple Silicon detected → enabling RAMEN_4_DEEP_BUILD_METAL")
    set(RAMEN_4_DEEP_BUILD_METAL ON)
  else()
    message(STATUS "Non-Apple Silicon → disabling RAMEN_4_DEEP_BUILD_METAL")
    set(RAMEN_4_DEEP_BUILD_METAL OFF)
  endif()
else()
  message(STATUS "RAMEN_4_DEEP_BUILD_METAL manually set to: ${RAMEN_4_DEEP_BUILD_METAL}")
endif()

# Now declare it as a cache variable (respects user-provided value)
set(RAMEN_4_DEEP_BUILD_METAL "${RAMEN_4_DEEP_BUILD_METAL}" CACHE BOOL "Enable Metal backend")

if(RAMEN_4_DEEP_BUILD_METAL)
  enable_language(OBJC)
  add_subdirectory(ramen_4_deep/metal)
endif()
