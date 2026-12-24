cmake_minimum_required(VERSION 3.16)
project(objectmodel_core CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Eigen3 3.3 REQUIRED NO_MODULE)

add_library(objectmodel_core SHARED twin_core.cpp)
target_link_libraries(objectmodel_core PRIVATE Eigen3::Eigen)
target_compile_options(objectmodel_core PRIVATE -Wall -Wextra -Wpedantic -Werror -O3)
set_target_properties(objectmodel_core PROPERTIES OUTPUT_NAME objectmodel_core)

# Optional: the humanoid IK step against MuJoCo's C API (cpp/ik_mujoco.cpp). It uses the headers and the
# shared library shipped in the `mujoco` Python wheel, so the Python bindings and this library load the
# same libmujoco. Skipped, with a message, when that wheel is not installed.
# the first python on PATH (the one that runs ObjectModel); override with -DOM_PYTHON=/path/to/python
find_program(OM_PYTHON NAMES python3 python)
if(OM_PYTHON)
  execute_process(COMMAND ${OM_PYTHON} -c "import mujoco, os; print(os.path.dirname(mujoco.__file__))"
                  OUTPUT_VARIABLE MUJOCO_PY_DIR OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
endif()
if(MUJOCO_PY_DIR AND EXISTS "${MUJOCO_PY_DIR}/include/mujoco/mujoco.h")
  file(GLOB MUJOCO_LIB "${MUJOCO_PY_DIR}/libmujoco.so*" "${MUJOCO_PY_DIR}/libmujoco*.dylib")
endif()
if(MUJOCO_LIB)
  list(GET MUJOCO_LIB 0 MUJOCO_LIB)
  add_library(objectmodel_mj SHARED ik_mujoco.cpp)
  target_include_directories(objectmodel_mj PRIVATE "${MUJOCO_PY_DIR}/include")
  target_link_libraries(objectmodel_mj PRIVATE Eigen3::Eigen "${MUJOCO_LIB}")
  target_compile_options(objectmodel_mj PRIVATE -Wall -Wextra -Wpedantic -Werror -O3)
  set_target_properties(objectmodel_mj PROPERTIES BUILD_RPATH "${MUJOCO_PY_DIR}")
  message(STATUS "objectmodel_mj: MuJoCo from ${MUJOCO_LIB}")
else()
  message(STATUS "objectmodel_mj skipped: the mujoco Python package (headers and library) was not found")
endif()
