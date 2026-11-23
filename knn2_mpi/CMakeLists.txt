cmake_minimum_required(VERSION 3.15)
project(knn2_mpi LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(MPI REQUIRED)

add_executable(cv main.cc crossValidation.cc mnist.cc knn.cc sample.cc mpi_utils.cc)
target_include_directories(cv PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(cv PRIVATE MPI::MPI_CXX)

include(CTest)
if(BUILD_TESTING)
  add_executable(knn2_tests tests.cc sample.cc knn.cc mnist.cc crossValidation.cc mpi_utils.cc)
  target_link_libraries(knn2_tests PRIVATE MPI::MPI_CXX)
  # Los tests unitarios se ejecutan con un solo proceso MPI.
  add_test(NAME knn2_tests
           COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 1
                   ${MPIEXEC_PREFLAGS} $<TARGET_FILE:knn2_tests> ${MPIEXEC_POSTFLAGS})
endif()
