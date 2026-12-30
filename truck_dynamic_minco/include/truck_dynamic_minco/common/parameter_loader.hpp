#pragma once

#include <string>

#include "truck_dynamic_minco/common/types.hpp"

namespace truck_dynamic_minco {

// Load and strictly validate VehicleParameters from a YAML file.
// Rejects missing keys, "REQUIRED" placeholders, non-finite values, or physically inconsistent values.
Result<VehicleParameters> loadVehicleParametersFromFile(
    const std::string& yaml_path);

// Load and strictly validate VehicleParameters from an in-memory YAML string.
Result<VehicleParameters> loadVehicleParametersFromYamlString(
    const std::string& yaml_content);

}  // namespace truck_dynamic_minco
