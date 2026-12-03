#include "mineops/haul_truck.hpp"
#include <algorithm>
#include <cmath>

namespace mineops {

HaulTruck::HaulTruck(TruckParams p) : p_(p) {}

void HaulTruck::reset(const Environment& env) {
    s_ = TruckState{};
    s_.tc = 75.0;
    s_.tt = env.ambient_c + 20.0;
    s_.tb = env.ambient_c + 15.0;
    s_.fuel = p_.fuel_init_l;
    s_.rpm = p_.idle_rpm;
}

static double heatW(const TruckParams& p, double load) {
    return p.q_rated_w * (p.idle_heat_frac + (1.0 - p.idle_heat_frac) * load);
}
static double uaW(const TruckParams& p, double fan, const FaultEffects& fx) {
    return p.ua0_w_per_k * fx.ua_factor * (0.6 + 0.4 * fan);
}

double HaulTruck::steadyCoolantC(double load, double fan, const Environment& env,
                                 const FaultEffects& fx) const {
    double f = std::min(fan, fx.fan_cap);
    return env.ambient_c + heatW(p_, load) / uaW(p_, f, fx);
}

void HaulTruck::update(double dt, double load, double fan_cmd, const Environment& env,
                       const FaultEffects& fx) {
    load = std::clamp(load, 0.0, 1.0);

    // Fan: first-order lag toward command, capped by fan fault.
    double fan_target = std::min(std::clamp(fan_cmd, 0.0, 1.0), fx.fan_cap);
    s_.fan += dt / p_.fan_tau_s * (fan_target - s_.fan);
    s_.fan = std::clamp(s_.fan, 0.0, 1.0);

    // Coolant: C dTc/dt = Q_engine - UA (Tc - Tamb), backward-Euler (unconditionally stable).
    double q = heatW(p_, load);
    double ua = uaW(p_, s_.fan, fx);
    double c = p_.coolant_capacity_j_per_k;
    s_.tc = (s_.tc + dt / c * (q + ua * env.ambient_c)) / (1.0 + dt * ua / c);

    // Engine speed and oil pressure (viscosity falls as coolant/oil heats).
    s_.rpm = p_.idle_rpm + (p_.rated_rpm - p_.idle_rpm) * load;
    double visc = std::clamp(1.0 - 0.006 * (s_.tc - 90.0), 0.5, 1.3);
    s_.po = p_.oil_kpa_rated * std::sqrt(s_.rpm / p_.rated_rpm) * visc * fx.lube_factor;

    // Transmission and brake temperature: first-order lags toward load-dependent targets.
    s_.tt += dt * ((env.ambient_c + 10.0 + 45.0 * load) - s_.tt) / 300.0;
    s_.tb += dt * ((env.ambient_c + 25.0) - s_.tb) / 200.0;

    // Longitudinal dynamics: m dv/dt = Ft - Fr - Fg - Fd.
    double m = p_.empty_mass_kg + env.payload_kg;
    const double g = 9.81;
    double theta = std::atan(env.grade);
    double p_wheel = p_.drivetrain_eff * p_.rated_power_w * load;
    double ft = std::min(p_wheel / std::max(s_.v, 1.5), p_.max_traction_n);
    double fr = p_.crr * m * g * std::cos(theta);
    double fg = m * g * std::sin(theta);
    double fd = 0.5 * p_.air_density * p_.cda_m2 * s_.v * s_.v;
    s_.v += dt * (ft - fr - fg - fd) / m;
    s_.v = std::clamp(s_.v, 0.0, p_.v_max_ms);

    s_.fuel = std::max(0.0, s_.fuel - dt * p_.fuel_rate_l_per_s_full * (p_.idle_heat_frac + (1.0 - p_.idle_heat_frac) * load));
}

}  // namespace mineops
