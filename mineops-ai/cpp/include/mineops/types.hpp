#pragma once
#include <string>

namespace mineops {

// Operating environment / scenario inputs (not faults).
struct Environment {
    double ambient_c = 30.0;
    double grade = 0.05;          // road gradient, rise/run (positive = uphill)
    double payload_kg = 200000.0;
};

// Measured (sensor) values published by the twin. The true internal state is kept separate.
struct Telemetry {
    double t = 0.0;               // simulation time of the sample [s]
    double coolant_c = 0.0;
    double oil_kpa = 0.0;
    double rpm = 0.0;
    double trans_c = 0.0;
    double brake_c = 0.0;
    double speed_ms = 0.0;
    double fuel_l = 0.0;
    double fan = 0.0;             // fan speed fraction 0..1
    double throttle = 0.0;        // driver / scenario demand 0..1
    double load_applied = 0.0;    // load after controller limiting 0..1
    double load_limit = 1.0;      // controller's current (rate-limited) load limit
    bool valid = true;
    std::string state = "RUNNING";  // RUNNING | DERATED | TRIPPED
};

}  // namespace mineops
