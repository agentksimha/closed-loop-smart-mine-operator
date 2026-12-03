#include "mineops/simulation.hpp"
#include <algorithm>

namespace mineops {

Simulation::Simulation(std::uint64_t seed) : rng_(seed) { configure(Environment{}, 0.0); }

void Simulation::configure(const Environment& env, double throttle) {
    bool first = log_.empty() && t_ == 0.0;
    env_ = env;
    throttle_ = std::clamp(throttle, 0.0, 1.0);
    if (first) {
        truck_.reset(env_);
        latest_ = Telemetry{};
    }
}

void Simulation::inject(const FaultSpec& f) {
    FaultSpec g = f;
    g.onset_s = t_ + f.onset_s;
    faults_.add(g);
}

void Simulation::clearFaults() { faults_.clear(); }

Telemetry Simulation::sample(const ControlOutput& co, const FaultEffects& fx) {
    std::normal_distribution<double> n01(0.0, 1.0);
    const TruckState& s = truck_.state();
    Telemetry m;
    m.t = t_;
    m.coolant_c = s.tc + fx.coolant_sensor_bias_c + 0.3 * n01(rng_);
    m.oil_kpa = s.po + 2.0 * n01(rng_);
    m.rpm = s.rpm + 5.0 * n01(rng_);
    m.trans_c = s.tt + 0.3 * n01(rng_);
    m.brake_c = s.tb + 0.3 * n01(rng_);
    m.speed_ms = std::max(0.0, s.v + 0.05 * n01(rng_));
    m.fuel_l = s.fuel;
    m.fan = s.fan;
    m.throttle = throttle_;
    m.load_applied = co.load_applied;
    m.load_limit = co.load_limit;
    m.valid = true;
    m.state = co.state;
    return m;
}

void Simulation::step(double seconds) {
    long n = static_cast<long>(seconds / kDt + 0.5);
    for (long i = 0; i < n; ++i) {
        FaultEffects fx = faults_.effects(t_);
        // Controller acts on the last sampled (measured) telemetry, like a real ECU.
        last_ctrl_ = ctrl_.update(kDt, throttle_, latest_);
        truck_.update(kDt, last_ctrl_.load_applied, last_ctrl_.fan_cmd, env_, fx);
        t_ += kDt;
        if (t_ + 1e-9 >= next_sensor_) {
            next_sensor_ += kSensorDt;
            if (!dropout_) latest_ = sample(last_ctrl_, fx);
        }
        if (t_ + 1e-9 >= next_log_) {
            next_log_ += kLogDt;
            if (!dropout_) log_.push_back(latest_);
        }
    }
}

std::vector<Telemetry> Simulation::history(double last_s) const {
    std::vector<Telemetry> out;
    double t0 = t_ - last_s;
    for (const auto& m : log_) if (m.t >= t0) out.push_back(m);
    return out;
}

GroundTruth Simulation::truth() const {
    return GroundTruth{t_, truck_.state().tc, truck_.state().po, faults_.specs()};
}

double nominalSteadyCoolantC(const HaulTruck& truck, const ControllerConfig& cc, double load, double ambient_c) {
    // Solve Tc = f(Tc), where f is the steady-state coolant temperature for the fan command that the
    // P-controller would issue at Tc. f is decreasing in Tc, so g(Tc) = f(Tc) - Tc has a unique root:
    // bisection (plain fixed-point iteration oscillates because the loop gain exceeds 1).
    Environment env;
    env.ambient_c = ambient_c;
    FaultEffects none;
    auto g = [&](double tc) {
        double fan = std::clamp((tc - cc.fan_t_low_c) / cc.fan_span_c, cc.fan_min, 1.0);
        return truck.steadyCoolantC(load, fan, env, none) - tc;
    };
    double lo = ambient_c, hi = ambient_c + 300.0;
    for (int i = 0; i < 80; ++i) {
        double mid = 0.5 * (lo + hi);
        (g(mid) > 0.0 ? lo : hi) = mid;
    }
    return 0.5 * (lo + hi);
}

}  // namespace mineops
