// JSON-lines front end for the supervisory decision engine. Appends every event to an immutable audit log.
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include "mineops/decision_engine.hpp"

using json = nlohmann::json;
using namespace mineops;

int main(int argc, char** argv) {
    std::string audit_path;
    for (int i = 1; i + 1 < argc; ++i) if (std::string(argv[i]) == "--audit") audit_path = argv[i + 1];
    std::ofstream audit;
    if (!audit_path.empty()) audit.open(audit_path, std::ios::app);
    DecisionEngine eng;
    unsigned long seq = 0;
    auto log = [&](const json& ev) {
        if (!audit.is_open()) return;
        json e = ev;
        e["seq"] = ++seq;
        audit << e.dump() << "\n";
        audit.flush();
    };

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        json out;
        try {
            json c = json::parse(line);
            std::string cmd = c.at("cmd");
            if (cmd == "validate") {
                const json& p = c.at("proposal");
                const json& s = c.at("snapshot");
                ActionProposal a;
                a.action_id = p.value("action_id", "");
                a.investigation_id = p.value("investigation_id", "");
                a.machine_id = p.value("machine_id", "");
                a.action_type = p.value("action_type", "");
                if (p.contains("params")) {
                    if (!p["params"].is_object()) throw std::runtime_error("params must be an object");
                    for (auto& [k, v] : p["params"].items()) {
                        if (!v.is_number()) throw std::runtime_error("param '" + k + "' must be numeric");
                        a.params[k] = v.get<double>();
                    }
                }
                MachineSnapshot m;
                m.machine_id = s.value("machine_id", "");
                m.now_s = s.value("now_s", 0.0);
                m.telemetry_t = s.value("telemetry_t", 0.0);
                m.sensors_valid = s.value("sensors_valid", false);
                m.state = s.value("state", "UNKNOWN");
                m.load_limit = s.value("load_limit", 1.0);
                m.coolant_c = s.value("coolant_c", 0.0);
                m.oil_kpa = s.value("oil_kpa", 0.0);
                auto r = eng.validate(a, m);
                out = {{"ok", true}, {"decision", toString(r.decision)}, {"action_class", toString(r.action_class)},
                       {"status", toString(r.status)}, {"requires_human_review", r.requires_human_review},
                       {"escalate", r.escalate}, {"rule_trace", r.rule_trace}, {"reasons", r.reasons}};
                log({{"event", "validate"}, {"action_id", a.action_id}, {"investigation_id", a.investigation_id},
                     {"action_type", a.action_type}, {"decision", out["decision"]}, {"reasons", r.reasons},
                     {"rule_trace", r.rule_trace}, {"now_s", m.now_s}});
            } else if (cmd == "human_decision" || cmd == "mark_executing" || cmd == "mark_executed" ||
                       cmd == "mark_verifying" || cmd == "report_outcome" || cmd == "expire") {
                std::string id = c.at("action_id");
                bool ok = false;
                if (cmd == "human_decision") ok = eng.humanDecision(id, c.at("approved"));
                else if (cmd == "mark_executing") ok = eng.markExecuting(id);
                else if (cmd == "mark_executed") ok = eng.markExecuted(id, c.value("ok", true));
                else if (cmd == "mark_verifying") ok = eng.markVerifying(id);
                else if (cmd == "report_outcome") ok = eng.reportOutcome(id, c.at("resolved"));
                else ok = eng.expire(id);
                out = {{"ok", ok}, {"status", toString(eng.status(id))}};
                if (!ok) out["error"] = "illegal lifecycle transition";
                log({{"event", cmd}, {"action_id", id}, {"accepted", ok}, {"status", out["status"]}});
            } else if (cmd == "status") {
                std::string id = c.at("action_id");
                out = {{"ok", eng.known(id)}, {"status", toString(eng.status(id))}};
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
