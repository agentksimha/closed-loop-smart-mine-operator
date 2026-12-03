// JSON-lines front end for the digital twin + low-level controller.
// One JSON object per line on stdin -> one JSON object per line on stdout.
#include <iostream>
#include <memory>
#include <nlohmann/json.hpp>
#include "mineops/simulation.hpp"

using json = nlohmann::json;
using namespace mineops;

static json tele(const Telemetry& m) {
    return {{"t", m.t}, {"coolant_c", m.coolant_c}, {"oil_kpa", m.oil_kpa}, {"rpm", m.rpm},
            {"trans_c", m.trans_c}, {"brake_c", m.brake_c}, {"speed_ms", m.speed_ms}, {"fuel_l", m.fuel_l},
            {"fan", m.fan}, {"throttle", m.throttle}, {"load_applied", m.load_applied},
            {"load_limit", m.load_limit}, {"valid", m.valid}, {"state", m.state}};
}

int main(int argc, char** argv) {
    std::uint64_t seed = 1;
    for (int i = 1; i + 1 < argc; ++i) if (std::string(argv[i]) == "--seed") seed = std::stoull(argv[i + 1]);
    auto sim = std::make_unique<Simulation>(seed);
    Environment env;
    double throttle = 0.0;

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        json out;
        try {
            json c = json::parse(line);
            std::string cmd = c.at("cmd");
            if (cmd == "configure") {
                if (c.contains("seed") && sim->time() == 0.0) sim = std::make_unique<Simulation>(c["seed"].get<std::uint64_t>());
                env.ambient_c = c.value("ambient_c", env.ambient_c);
                env.grade = c.value("grade", env.grade);
                env.payload_kg = c.value("payload_kg", env.payload_kg);
                throttle = c.value("throttle", throttle);
                sim->configure(env, throttle);
                out = {{"ok", true}};
            } else if (cmd == "step") {
                double s = c.at("seconds");
                if (s < 0 || s > 7200) throw std::runtime_error("seconds out of range");
                sim->step(s);
                out = {{"ok", true}, {"t", sim->time()}, {"telemetry", tele(sim->latest())}};
            } else if (cmd == "telemetry") {
                out = {{"ok", true}, {"now_s", sim->time()}, {"telemetry", tele(sim->latest())}};
            } else if (cmd == "history") {
                auto h = sim->history(c.value("last_s", 600.0));
                json arr = json::array();
                for (const auto& m : h) arr.push_back(tele(m));
                out = {{"ok", true}, {"now_s", sim->time()}, {"history", arr}};
            } else if (cmd == "inject_fault") {
                auto ft = parseFault(c.at("type"));
                if (!ft) throw std::runtime_error("unknown fault type");
                sim->inject(FaultSpec{*ft, c.value("severity", 0.3), c.value("onset_s", 0.0), c.value("ramp_s", 60.0)});
                out = {{"ok", true}};
            } else if (cmd == "clear_faults") {
                sim->clearFaults();
                out = {{"ok", true}};
            } else if (cmd == "set_load_limit") {
                double acc = sim->requestLoadLimit(c.at("value"));
                out = {{"ok", true}, {"accepted_target", acc}, {"rate_limited", true}};
            } else if (cmd == "reset_trip") {
                sim->resetTrip();
                out = {{"ok", true}};
            } else if (cmd == "sensor_dropout") {
                sim->setSensorDropout(c.at("on"));
                out = {{"ok", true}};
            } else if (cmd == "nominal_model") {
                double tc = nominalSteadyCoolantC(sim->truck(), sim->controller().config(), c.at("load"),
                                                  c.value("ambient_c", sim->environment().ambient_c));
                out = {{"ok", true}, {"steady_coolant_c", tc}};
            } else if (cmd == "ground_truth") {
                auto g = sim->truth();
                json f = json::array();
                for (const auto& s : g.faults) f.push_back({{"type", toString(s.type)}, {"severity", s.severity}});
                out = {{"ok", true}, {"t", g.t}, {"coolant_c", g.coolant_c}, {"oil_kpa", g.oil_kpa}, {"faults", f}};
            } else if (cmd == "quit") {
                std::cout << json{{"ok", true}}.dump() << std::endl;
                return 0;
            } else {
                throw std::runtime_error("unknown cmd");
            }
        } catch (const std::exception& e) {
            out = {{"ok", false}, {"error", e.what()}};
        }
        std::cout << out.dump() << std::endl;
    }
    return 0;
}
