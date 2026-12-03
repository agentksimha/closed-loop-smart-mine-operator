#pragma once
#include <string>
#include "mineops/types.hpp"

namespace mineops {

struct ControllerConfig {
    // fan: proportional on measured coolant temperature
    double fan_t_low_c = 78.0, fan_span_c = 12.0, fan_min = 0.2;
    // independent protection (works with no AI and no network)
    double derate_c = 105.0, derate_release_c = 100.0, derate_limit = 0.4, trip_c = 112.0;
    // supervisory load-limit handling
    double min_load_limit = 0.3;   // saturation: supervisory requests below this are clamped
    double rate_per_s = 0.05;      // max change of load limit per second
};

struct ControlOutput {
    double load_applied = 0.0;
    double fan_cmd = 0.2;
    double load_limit = 1.0;
    std::string state = "RUNNING";
};

// Deterministic low-level controller: fan P-control, rate-limited/saturated load limiter,
// latching protective derate and trip. Uses MEASURED signals only.
class LowLevelController {
public:
    explicit LowLevelController(ControllerConfig c = {}) : cfg_(c) {}
    ControlOutput update(double dt, double throttle, const Telemetry& meas);
    double requestLoadLimit(double v);   // returns the accepted (saturated) target
    void resetTrip();
    bool tripped() const { return tripped_; }
    double targetLimit() const { return target_; }
    const ControllerConfig& config() const { return cfg_; }

private:
    ControllerConfig cfg_;
    double limit_ = 1.0, target_ = 1.0;
    bool derate_ = false, tripped_ = false;
};

}  // namespace mineops
