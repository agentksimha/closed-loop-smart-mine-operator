#pragma once
#include <cstdint>
#include <random>
#include <vector>
#include "mineops/controller.hpp"
#include "mineops/faults.hpp"
#include "mineops/haul_truck.hpp"
#include "mineops/types.hpp"

namespace mineops {

struct GroundTruth {
    double t, coolant_c, oil_kpa;
    std::vector<FaultSpec> faults;   // for evaluation only - never shown to the agent
};

// Fixed-step deterministic simulation: physics 10 ms, sensors 100 ms, telemetry log 1 s.
class Simulation {
public:
    explicit Simulation(std::uint64_t seed = 1);
    void configure(const Environment& env, double throttle);
    void inject(const FaultSpec& f);   // onset_s is RELATIVE to the current sim time
    void clearFaults();
    void step(double seconds);
    double requestLoadLimit(double v) { return ctrl_.requestLoadLimit(v); }
    void resetTrip() { ctrl_.resetTrip(); }
    void setSensorDropout(bool on) { dropout_ = on; }   // telemetry stops updating (test hook)

    double time() const { return t_; }
    const Telemetry& latest() const { return latest_; }
    std::vector<Telemetry> history(double last_s) const;
    GroundTruth truth() const;
    const HaulTruck& truck() const { return truck_; }
    const LowLevelController& controller() const { return ctrl_; }
    const Environment& environment() const { return env_; }

private:
    Telemetry sample(const ControlOutput& co, const FaultEffects& fx);

    static constexpr double kDt = 0.01, kSensorDt = 0.1, kLogDt = 1.0;
    HaulTruck truck_;
    LowLevelController ctrl_;
    FaultInjector faults_;
    Environment env_;
    double throttle_ = 0.0;
    double t_ = 0.0, next_sensor_ = 0.0, next_log_ = 0.0;
    ControlOutput last_ctrl_;
    Telemetry latest_;
    std::vector<Telemetry> log_;
    std::mt19937_64 rng_;
    bool dropout_ = false;
};

// Fault-free steady-state coolant temperature the nominal model predicts for a given load and ambient
// (solves the fan P-control fixed point). Used as the model-based residual reference.
double nominalSteadyCoolantC(const HaulTruck& truck, const ControllerConfig& cc, double load, double ambient_c);

}  // namespace mineops
