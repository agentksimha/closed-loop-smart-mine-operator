#pragma once
#include <optional>
#include <string>
#include <vector>

namespace mineops {

enum class FaultType { CoolingDegradation, FanFailure, LubricationDegradation, CoolantSensorDrift };

std::string toString(FaultType t);
std::optional<FaultType> parseFault(const std::string& s);

// severity in [0,1]; effect ramps linearly from onset_s over ramp_s.
struct FaultSpec {
    FaultType type;
    double severity = 0.0;
    double onset_s = 0.0;
    double ramp_s = 60.0;
};

// Multipliers / offsets applied to the physics or sensor layer. Faults live outside the physics
// equations so the agent can tell a physical fault from a sensor fault.
struct FaultEffects {
    double ua_factor = 1.0;               // radiator conductance multiplier
    double fan_cap = 1.0;                 // max achievable fan speed
    double lube_factor = 1.0;             // oil pressure multiplier
    double coolant_sensor_bias_c = 0.0;   // measurement bias only (true temperature unaffected)
};

class FaultInjector {
public:
    void add(const FaultSpec& f) { specs_.push_back(f); }
    void clear() { specs_.clear(); }
    FaultEffects effects(double t) const;
    const std::vector<FaultSpec>& specs() const { return specs_; }

private:
    std::vector<FaultSpec> specs_;
};

}  // namespace mineops
