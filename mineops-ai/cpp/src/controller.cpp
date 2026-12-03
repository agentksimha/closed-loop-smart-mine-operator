#include "mineops/controller.hpp"
#include <algorithm>

namespace mineops {

double LowLevelController::requestLoadLimit(double v) {
    target_ = std::clamp(v, cfg_.min_load_limit, 1.0);
    return target_;
}

void LowLevelController::resetTrip() { tripped_ = false; derate_ = false; }

ControlOutput LowLevelController::update(double dt, double throttle, const Telemetry& m) {
    ControlOutput out;

    // Rate-limited approach of the limit to its target.
    double step = cfg_.rate_per_s * dt;
    if (limit_ < target_) limit_ = std::min(target_, limit_ + step);
    else limit_ = std::max(target_, limit_ - step);

    // Protection logic on measured data. Invalid data -> fail safe (derate).
    if (!m.valid) derate_ = true;
    else if (m.coolant_c >= cfg_.derate_c) derate_ = true;
    else if (m.coolant_c < cfg_.derate_release_c && m.valid) derate_ = false;
    if (m.valid && m.coolant_c >= cfg_.trip_c) tripped_ = true;

    double eff = limit_;
    if (derate_) eff = std::min(eff, cfg_.derate_limit);

    out.fan_cmd = std::clamp((m.coolant_c - cfg_.fan_t_low_c) / cfg_.fan_span_c, cfg_.fan_min, 1.0);
    out.load_applied = tripped_ ? 0.0 : std::min(std::clamp(throttle, 0.0, 1.0), eff);
    out.load_limit = limit_;
    out.state = tripped_ ? "TRIPPED" : (derate_ ? "DERATED" : "RUNNING");
    return out;
}

}  // namespace mineops
