cmake_minimum_required(VERSION 3.13.4)

# Minimum versions of what deal.II itself does not pin down for us.
set(OP4FDD_MIN_TRILINOS_VERSION 13.4.1)
set(OP4FDD_MIN_GCC_VERSION 11.4.0)
set(OP4FDD_MIN_CLANG_VERSION 15)
set(OP4FDD_MIN_OPENMPI_VERSION 4.0.3)

# ---------------------------------------------------------------------------
# Dependency scan. Everything the examples need is checked at configuration
# time, and all the problems are reported together before anything is built.
# ---------------------------------------------------------------------------
find_package(deal.II 9.8.0 QUIET
  HINTS ${deal.II_DIR} ${DEAL_II_DIR} ../ ../../ $ENV{DEAL_II_DIR}
)

# find_package() also accepts a partly removed installation, which still has its
# configuration files but not the macros, hence the second condition.
if(NOT deal.II_FOUND OR NOT COMMAND deal_ii_initialize_cached_variables)
  message(FATAL_ERROR "\n"
    "*** Could not locate a usable, recent enough version of deal.II. ***\n\n"
    "OP4FDD requires deal.II 9.8.0 or newer (CMake ended up looking at\n"
    "\"${deal.II_DIR}\"). You may want to either pass a flag\n"
    "-DDEAL_II_DIR=/path/to/deal.II to cmake or set an environment variable\n"
    "\"DEAL_II_DIR\" that contains this path."
  )
endif()

# The compiler comes from deal.II, so this has to happen before project().
deal_ii_initialize_cached_variables()
project(OP4FDD LANGUAGES CXX)

set(_problems "")

foreach(_feature MPI P4EST TRILINOS MUPARSER UMFPACK MUMPS)
  if(NOT DEAL_II_WITH_${_feature})
    string(APPEND _problems
      "  - deal.II has to be configured with DEAL_II_WITH_${_feature} = ON\n")
  endif()
endforeach()

if(DEAL_II_WITH_TRILINOS AND
   DEAL_II_TRILINOS_VERSION VERSION_LESS OP4FDD_MIN_TRILINOS_VERSION)
  string(APPEND _problems
    "  - Trilinos ${OP4FDD_MIN_TRILINOS_VERSION} or newer is required, "
    "but deal.II uses ${DEAL_II_TRILINOS_VERSION}\n")
endif()

if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND
   CMAKE_CXX_COMPILER_VERSION VERSION_LESS OP4FDD_MIN_GCC_VERSION)
  string(APPEND _problems
    "  - gcc ${OP4FDD_MIN_GCC_VERSION} or newer is required, "
    "but found ${CMAKE_CXX_COMPILER_VERSION}\n")
elseif(CMAKE_CXX_COMPILER_ID STREQUAL "Clang" AND
       CMAKE_CXX_COMPILER_VERSION VERSION_LESS OP4FDD_MIN_CLANG_VERSION)
  string(APPEND _problems
    "  - clang ${OP4FDD_MIN_CLANG_VERSION} or newer is required, "
    "but found ${CMAKE_CXX_COMPILER_VERSION}\n")
endif()

# The launcher should belong to the MPI library the programs are linked against.
# With several MPI installations DEAL_II_MPIEXEC can point to another one, and a
# mismatched "mpirun -np N" can start N independent serial runs. So prefer the
# launcher that sits next to the compiler wrapper.
get_filename_component(_compiler_dir "${CMAKE_CXX_COMPILER}" DIRECTORY)
find_program(OP4FDD_MPIEXEC NAMES mpirun mpiexec
  PATHS "${_compiler_dir}" NO_DEFAULT_PATH
  DOC "MPI launcher matching the MPI library deal.II was built with."
)
if(NOT OP4FDD_MPIEXEC)
  set(OP4FDD_MPIEXEC "${DEAL_II_MPIEXEC}" CACHE FILEPATH
    "MPI launcher matching the MPI library deal.II was built with." FORCE)
endif()

# Only Open MPI has a version requirement. Other implementations (Intel MPI, for
# instance) are accepted as they are.
set(_mpi_version "unknown")
if(OP4FDD_MPIEXEC)
  execute_process(COMMAND "${OP4FDD_MPIEXEC}" --version
    OUTPUT_VARIABLE _mpi_version_output ERROR_QUIET TIMEOUT 20)
  string(REGEX MATCH "[^\n]+" _mpi_version "${_mpi_version_output}")
  if(_mpi_version MATCHES "Open MPI\\) ([0-9.]+)")
    set(_openmpi_version "${CMAKE_MATCH_1}")
    if(_openmpi_version VERSION_LESS OP4FDD_MIN_OPENMPI_VERSION)
      string(APPEND _problems
        "  - Open MPI ${OP4FDD_MIN_OPENMPI_VERSION} or newer is required, "
        "but found ${_openmpi_version}\n")
    endif()
  endif()
endif()

message(STATUS "")
message(STATUS "OP4FDD dependency scan:")
message(STATUS "  deal.II      : ${DEAL_II_PACKAGE_VERSION} (${DEAL_II_PATH})")
message(STATUS "  Compiler     : ${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION} (${CMAKE_CXX_COMPILER})")
message(STATUS "  MPI launcher : ${OP4FDD_MPIEXEC} (${_mpi_version})")
message(STATUS "  Trilinos     : ${DEAL_II_TRILINOS_VERSION}")
message(STATUS "  p4est        : ${DEAL_II_P4EST_VERSION}")
message(STATUS "  MUMPS        : ${DEAL_II_MUMPS_VERSION}")
message(STATUS "  UMFPACK      : ${DEAL_II_UMFPACK_VERSION}")
message(STATUS "  muParser     : ${DEAL_II_MUPARSER_VERSION}")
message(STATUS "  Build type   : ${CMAKE_BUILD_TYPE}")
if(NOT CMAKE_BUILD_TYPE STREQUAL "Release")
  message(STATUS "                 (pass -DCMAKE_BUILD_TYPE=Release for production runs)")
endif()
message(STATUS "")

if(_problems)
  message(FATAL_ERROR "\n"
    "*** OP4FDD cannot be configured with the dependencies found: ***\n\n"
    "${_problems}\n"
    "Rebuild deal.II accordingly and point to it with -DDEAL_II_DIR=/path/to/deal.II."
  )
endif()

# ---------------------------------------------------------------------------
# The examples. The executables are generated in the top level build directory.
# ---------------------------------------------------------------------------
foreach(_example
    elliptic_interface_riesz
    immersed_elasticity_riesz_mpi
    immersed_elasticity_riesz_matrix_free)
  add_executable(${_example} examples/${_example}.cc)
  target_include_directories(${_example} PRIVATE include)
  deal_ii_setup_target(${_example})
endforeach()

# Keep this last: reaching it means that the configuration was successful.
message("
******************************************************************************
*                                                                            *
*   Welcome to the OP4FDD: Operator Preconditioning for Fictitious Domain    *
*   Discretizations suite!                                                   *
*                                                                            *
*   Please refer to README.md for instructions on how to run experiments.    *
*                                                                            *
*   Marco Feder (marco.feder@sissa.it)                                       *
*                                                                            *
******************************************************************************
")
