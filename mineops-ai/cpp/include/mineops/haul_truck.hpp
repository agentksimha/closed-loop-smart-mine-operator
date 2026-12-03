#pragma once
#include "mineops/faults.hpp"
#include "mineops/types.hpp"

namespace mineops {

// ILLUSTRATIVE parameters of a ~220 t class rigid-frame haul truck. These are NOT OEM data and
// are not calibrated to any real machine.
struct TruckParams {
    double empty_mass_kg = 200000.0;
    double rated_power_w = 1.9e6;
    double drivetrain_eff = 0.88;
    double max_traction_n = 700000.0;
    double crr = 0.03;                 // rolling resistance coefficient
    double cda_m2 = 36.0;              // drag area
    double air_density = 1.2;
    double v_max_ms = 15.0;
    double idle_rpm = 700.0;
    double rated_rpm = 1900.0;
    // thermal
    double q_rated_w = 600e3;          // heat rejected to coolant at full load
    double idle_heat_frac = 0.15;
    double ua0_w_per_k = 9500.0;       // radiator conductance, fan at 100 %, no fault
    double coolant_capacity_j_per_k = 1.0e6;
    // lubrication
    double oil_kpa_rated = 450.0;
    // misc
    double fuel_init_l = 3000.0;
    double fuel_rate_l_per_s_full = 0.139;
    double fan_tau_s = 5.0;
};

struct TruckState {
    double v = 0.0, rpm = 700.0, tc = 75.0, po = 300.0, tt = 50.0, tb = 45.0;
    double fuel = 3000.0, fan = 0.2;
};

class HaulTruck {
public:
    explicit HaulTruck(TruckParams p = {});
    void reset(const Environment& env);
    // Semi-implicit (backward-Euler for the stiff thermal term) fixed-step update.
    void update(double dt, double load_applied, double fan_cmd, const Environment& env,
                const FaultEffects& fx);
    const TruckState& state() const { return s_; }
    const TruckParams& params() const { return p_; }
    // Analytic steady-state coolant temperature for given load/fan/fault (used by tests & agent tools).
    double steadyCoolantC(double load, double fan, const Environment& env, const FaultEffects& fx) const;

private:
    TruckParams p_;
    TruckState s_;
};

}  // namespace mineops
