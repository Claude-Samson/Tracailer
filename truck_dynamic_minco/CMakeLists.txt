cmake_minimum_required(VERSION 3.16)
project(truck_dynamic_minco VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(TRUCK_DYNAMIC_MINCO_BUILD_TESTS "Build Catch2 unit tests" ON)

find_package(Eigen3 REQUIRED NO_MODULE)
find_package(yaml-cpp REQUIRED)

add_library(truck_dynamic_minco_core STATIC
  src/common/parameter_loader.cpp
  src/hitch/hitch_kinematics.cpp
  src/tire/tire_model.cpp
  src/tire/load_transfer.cpp
  src/actuator/actuator_model.cpp
  src/vehicle_model/planar_4dof_dynamics.cpp
  src/vehicle_model/articulated_truck_model.cpp
  src/minco/single_trailer_trajectory.cpp
  src/collision/body_collision.cpp
  src/speed_optimizer/speed_profile_optimizer.cpp
  src/feasibility/dynamic_feasibility_validator.cpp
  src/feasibility/stage_a_planner.cpp
)
set_target_properties(truck_dynamic_minco_core PROPERTIES
  POSITION_INDEPENDENT_CODE ON
)

add_library(truck_dynamic_minco::core ALIAS truck_dynamic_minco_core)

add_library(truck_dynamic_minco_capi SHARED
  src/interfaces/c_api.cpp
)
target_link_libraries(truck_dynamic_minco_capi
  PRIVATE
    truck_dynamic_minco::core
)

add_library(truck_dynamic_minco_gaea_adapter STATIC
  src/adapters/gaea_adapter.cpp
)
target_link_libraries(truck_dynamic_minco_gaea_adapter
  PUBLIC
    truck_dynamic_minco::core
)
target_compile_options(truck_dynamic_minco_gaea_adapter
  PRIVATE
    -Wall -Wextra -Wpedantic -Werror=return-type
)

add_executable(benchmark_stage_a_realtime
  benchmarks/benchmark_stage_a_realtime.cpp
)
target_link_libraries(benchmark_stage_a_realtime
  PRIVATE
    truck_dynamic_minco_gaea_adapter
    truck_dynamic_minco::core
)
target_compile_options(benchmark_stage_a_realtime
  PRIVATE
    -Wall -Wextra -Wpedantic -Werror=return-type
)

add_executable(replay_eval_cli
  tools/replay_eval_cli.cpp
)
target_link_libraries(replay_eval_cli
  PRIVATE
    truck_dynamic_minco_capi
    truck_dynamic_minco::core
)

target_include_directories(truck_dynamic_minco_core
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

target_link_libraries(truck_dynamic_minco_core
  PUBLIC
    Eigen3::Eigen
    yaml-cpp
)

target_compile_options(truck_dynamic_minco_core
  PRIVATE
    -Wall -Wextra -Wpedantic -Werror=return-type
)

target_compile_definitions(truck_dynamic_minco_core
  PUBLIC
    TRUCK_DYNAMIC_MINCO_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
)

if(TRUCK_DYNAMIC_MINCO_BUILD_TESTS)
  enable_testing()
  find_package(Catch2 3 REQUIRED)

  add_executable(test_parameter_contract
    tests/test_parameter_contract.cpp
  )
  target_link_libraries(test_parameter_contract
    PRIVATE
      truck_dynamic_minco::core
      Catch2::Catch2WithMain
  )
  add_test(NAME test_parameter_contract COMMAND test_parameter_contract)

  add_executable(test_hitch_kinematics
    tests/test_hitch_kinematics.cpp
  )
  target_link_libraries(test_hitch_kinematics
    PRIVATE
      truck_dynamic_minco::core
      Catch2::Catch2WithMain
  )
  add_test(NAME test_hitch_kinematics COMMAND test_hitch_kinematics)

  add_executable(hitch_eval_cli
    tests/hitch_eval_cli.cpp
  )
  target_link_libraries(hitch_eval_cli
    PRIVATE
      truck_dynamic_minco::core
  )

  add_executable(test_planar_4dof_dynamics
    tests/test_planar_4dof_dynamics.cpp
  )
  target_link_libraries(test_planar_4dof_dynamics
    PRIVATE
      truck_dynamic_minco::core
      Catch2::Catch2WithMain
  )
  add_test(NAME test_planar_4dof_dynamics COMMAND test_planar_4dof_dynamics)

  add_executable(dynamics_eval_cli
    tests/dynamics_eval_cli.cpp
  )
  target_link_libraries(dynamics_eval_cli
    PRIVATE
      truck_dynamic_minco::core
  )

  add_executable(test_tire_actuator_and_plant
    tests/test_tire_actuator_and_plant.cpp
  )
  target_link_libraries(test_tire_actuator_and_plant
    PRIVATE
      truck_dynamic_minco::core
      Catch2::Catch2WithMain
  )
  add_test(NAME test_tire_actuator_and_plant COMMAND test_tire_actuator_and_plant)

  add_executable(truck_sim_cli
    tests/truck_sim_cli.cpp
  )
  target_link_libraries(truck_sim_cli
    PRIVATE
      truck_dynamic_minco::core
  )

  add_executable(test_c_api_and_replay
    tests/test_c_api_and_replay.cpp
  )
  target_link_libraries(test_c_api_and_replay
    PRIVATE
      truck_dynamic_minco_capi
      truck_dynamic_minco::core
      Catch2::Catch2WithMain
  )
  add_test(NAME test_c_api_and_replay COMMAND test_c_api_and_replay)

  add_executable(test_minco_and_collision
    tests/test_minco_and_collision.cpp
  )
  target_link_libraries(test_minco_and_collision
    PRIVATE
      truck_dynamic_minco::core
      Catch2::Catch2WithMain
  )
  add_test(NAME test_minco_and_collision COMMAND test_minco_and_collision)

  add_executable(test_stage_a_feasibility
    tests/test_stage_a_feasibility.cpp
  )
  target_link_libraries(test_stage_a_feasibility
    PRIVATE
      truck_dynamic_minco::core
      Catch2::Catch2WithMain
  )
  add_test(NAME test_stage_a_feasibility COMMAND test_stage_a_feasibility)

  add_executable(test_gaea_adapter_p3
    tests/test_gaea_adapter_p3.cpp
  )
  target_link_libraries(test_gaea_adapter_p3
    PRIVATE
      truck_dynamic_minco_gaea_adapter
      truck_dynamic_minco::core
      Catch2::Catch2WithMain
      pthread
  )
  target_compile_options(test_gaea_adapter_p3
    PRIVATE
      -Wall -Wextra -Wpedantic -Werror=return-type
  )
  add_test(NAME test_gaea_adapter_p3 COMMAND test_gaea_adapter_p3)
endif()
