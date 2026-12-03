#include "mineops/faults.hpp"
#include <algorithm>

namespace mineops {

std::string toString(FaultType t) {
    switch (t) {
        case FaultType::CoolingDegradation: return "cooling_degradation";
        case FaultType::FanFailure: return "fan_failure";
        case FaultType::LubricationDegradation: return "lubrication_degradation";
        case FaultType::CoolantSensorDrift: return "coolant_sensor_drift";
    }
    return "unknown";
}

std::optional<FaultType> parseFault(const std::string& s) {
    for (auto t : {FaultType::CoolingDegradation, FaultType::FanFailure,
                   FaultType::LubricationDegradation, FaultType::CoolantSensorDrift})
        if (toString(t) == s) return t;
    return std::nullopt;
}

FaultEffects FaultInjector::effects(double t) const {
    FaultEffects e;
    for (const auto& f : specs_) {
        if (t < f.onset_s) continue;
        double r = f.ramp_s <= 0.0 ? 1.0 : std::clamp((t - f.onset_s) / f.ramp_s, 0.0, 1.0);
        double s = std::clamp(f.severity, 0.0, 1.0) * r;
        switch (f.type) {
            case FaultType::CoolingDegradation: e.ua_factor *= (1.0 - 0.7 * s); break;
            case FaultType::FanFailure: e.fan_cap = std::min(e.fan_cap, 1.0 - s); break;
            case FaultType::LubricationDegradation: e.lube_factor *= (1.0 - 0.5 * s); break;
            case FaultType::CoolantSensorDrift: e.coolant_sensor_bias_c += 25.0 * s; break;
        }
    }
    return e;
}

}  // namespace mineops
