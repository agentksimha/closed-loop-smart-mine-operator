#include "mineops/decision_engine.hpp"
#include <cmath>

namespace mineops {

std::string toString(Decision d) {
    switch (d) {
        case Decision::APPROVED: return "APPROVED";
        case Decision::REJECTED: return "REJECTED";
        case Decision::HUMAN_APPROVAL_REQUIRED: return "HUMAN_APPROVAL_REQUIRED";
    }
    return "?";
}
std::string toString(ActionClass c) {
    switch (c) {
        case ActionClass::INFORMATIONAL: return "INFORMATIONAL";
        case ActionClass::ADVISORY: return "ADVISORY";
        case ActionClass::OPERATIONAL: return "OPERATIONAL";
        default: return "UNKNOWN";
    }
}
std::string toString(ActionStatus s) {
    static const char* n[] = {"PROPOSED", "VALIDATING", "REJECTED", "AWAITING_HUMAN", "DENIED", "AUTHORIZED",
                              "EXECUTING", "FAILED", "COMPLETED", "VERIFYING", "SUCCESS", "UNRESOLVED",
                              "EXPIRED", "CANCELLED", "SUPERSEDED"};
    return n[static_cast<int>(s)];
}

ActionClass DecisionEngine::classify(const std::string& t) {
    if (t == "CREATE_ALERT" || t == "GENERATE_REPORT") return ActionClass::INFORMATIONAL;
    if (t == "RECOMMEND_INSPECTION") return ActionClass::ADVISORY;
    if (t == "REDUCE_LOAD" || t == "INITIATE_SIMULATED_SHUTDOWN") return ActionClass::OPERATIONAL;
    return ActionClass::UNKNOWN;
}

static bool finite(double x) { return std::isfinite(x); }

DecisionResult DecisionEngine::validate(const ActionProposal& a, const MachineSnapshot& s) {
    DecisionResult r;
    auto pass = [&](const char* id) { r.rule_trace.push_back(std::string(id) + ":PASS"); };
    auto reject = [&](const char* id, const std::string& why) {
        r.rule_trace.push_back(std::string(id) + ":FAIL");
        r.reasons.push_back(why);
        r.decision = Decision::REJECTED;
        r.status = ActionStatus::REJECTED;
        return r;
    };

    // R01 idempotency: an action id can be validated exactly once. Checked first so a replay
    // never overwrites or re-authorises an earlier record.
    if (a.action_id.empty()) return reject("R01_ACTION_ID", "missing action_id");
    if (actions_.count(a.action_id)) return reject("R01_ACTION_ID", "duplicate action_id (replay rejected)");
    pass("R01_ACTION_ID");

    Record rec;
    rec.proposal = a;
    rec.created_s = s.now_s;
    rec.status = ActionStatus::VALIDATING;
    auto commit = [&](DecisionResult res) {
        rec.status = res.status;
        rec.cls = res.action_class;
        actions_[a.action_id] = rec;
        return res;
    };
    auto rej = [&](const char* id, const std::string& why) {
        auto res = reject(id, why);
        res.action_class = rec.cls;
        return commit(res);
    };

    rec.cls = classify(a.action_type);
    r.action_class = rec.cls;

    if (a.investigation_id.empty()) return rej("R02_INVESTIGATION", "missing investigation_id");
    pass("R02_INVESTIGATION");

    if (!cfg_.registered_machines.count(a.machine_id)) return rej("R03_MACHINE_REGISTERED", "machine not registered");
    if (a.machine_id != s.machine_id) return rej("R03_MACHINE_REGISTERED", "proposal machine does not match snapshot machine");
    pass("R03_MACHINE_REGISTERED");

    if (rec.cls == ActionClass::UNKNOWN) return rej("R04_ACTION_TYPE", "unknown action_type '" + a.action_type + "'");
    pass("R04_ACTION_TYPE");

    // R05 parameter schema + bounds (unknown keys are rejected, values must be finite).
    for (const auto& kv : a.params) {
        bool allowed = (a.action_type == "REDUCE_LOAD" && kv.first == "load_limit");
        if (!allowed) return rej("R05_PARAMS", "parameter '" + kv.first + "' not permitted for " + a.action_type);
        if (!finite(kv.second)) return rej("R05_PARAMS", "non-finite parameter value");
    }
    if (a.action_type == "REDUCE_LOAD") {
        auto it = a.params.find("load_limit");
        if (it == a.params.end()) return rej("R05_PARAMS", "REDUCE_LOAD requires load_limit");
        double v = it->second;
        if (v < cfg_.min_load_limit || v > 1.0) return rej("R05_PARAMS", "load_limit outside permitted range");
        if (!(v < s.load_limit - 1e-9)) return rej("R05_PARAMS", "REDUCE_LOAD must lower the current limit");
    }
    pass("R05_PARAMS");

    Investigation& inv = investigations_[a.investigation_id];

    if (rec.cls == ActionClass::OPERATIONAL) {
        // R06 telemetry freshness / validity - stale or invalid data cannot authorise an intervention.
        if (!s.sensors_valid) return rej("R06_TELEMETRY", "sensor data flagged invalid");
        if (s.now_s - s.telemetry_t > cfg_.max_telemetry_age_s) return rej("R06_TELEMETRY", "telemetry is stale");
        if (s.coolant_c < cfg_.coolant_min_c || s.coolant_c > cfg_.coolant_max_c ||
            s.oil_kpa < cfg_.oil_min_kpa || s.oil_kpa > cfg_.oil_max_kpa || !finite(s.coolant_c) || !finite(s.oil_kpa))
            return rej("R06_TELEMETRY", "implausible sensor reading");
        pass("R06_TELEMETRY");

        // R07 interlock: tripped machine accepts no new operational action.
        if (s.state == "TRIPPED") return rej("R07_INTERLOCK", "machine is TRIPPED; interlock not clear");
        pass("R07_INTERLOCK");

        // R08 one outstanding operational action per investigation (no contradictory/overlapping actions).
        if (!inv.last_action_id.empty()) {
            auto st = actions_.at(inv.last_action_id).status;
            if (st == ActionStatus::AWAITING_HUMAN || st == ActionStatus::AUTHORIZED || st == ActionStatus::EXECUTING ||
                st == ActionStatus::COMPLETED || st == ActionStatus::VERIFYING)
                return rej("R08_NO_OVERLAP", "previous operational action still in progress");
        }
        pass("R08_NO_OVERLAP");

        // R09 attempt budget -> escalate instead of retrying.
        if (inv.operational_attempts >= cfg_.max_operational_attempts) {
            r.escalate = true;
            return rej("R09_ATTEMPT_BUDGET", "operational attempt budget exhausted; escalate to human");
        }
        pass("R09_ATTEMPT_BUDGET");

        // R10 cooldown between interventions.
        if (s.now_s - inv.last_operational_s < cfg_.cooldown_s) return rej("R10_COOLDOWN", "cooldown period not elapsed");
        pass("R10_COOLDOWN");
    }

    // R11 approval policy.
    r.status = ActionStatus::AUTHORIZED;
    r.decision = Decision::APPROVED;
    switch (rec.cls) {
        case ActionClass::INFORMATIONAL:
            r.reasons.push_back("informational action auto-approved");
            break;
        case ActionClass::ADVISORY:
            r.requires_human_review = true;
            r.reasons.push_back("advisory recommendation recorded for human review; no actuation");
            break;
        case ActionClass::OPERATIONAL: {
            bool need_human = false;
            if (a.action_type == "INITIATE_SIMULATED_SHUTDOWN") { need_human = true; r.reasons.push_back("shutdown always needs human approval"); }
            if (a.action_type == "REDUCE_LOAD" &&
                s.load_limit - a.params.at("load_limit") > cfg_.auto_authorise_max_reduction + 1e-9) {
                need_human = true; r.reasons.push_back("reduction exceeds auto-authorise limit");
            }
            if (inv.had_unresolved) { need_human = true; r.reasons.push_back("previous intervention unresolved; human approval required"); }
            if (need_human) { r.decision = Decision::HUMAN_APPROVAL_REQUIRED; r.status = ActionStatus::AWAITING_HUMAN; r.requires_human_review = true; }
            else r.reasons.push_back("small reduction within auto-authorise limit");
            inv.operational_attempts += 1;
            inv.last_operational_s = s.now_s;
            inv.last_action_id = a.action_id;
            break;
        }
        default: break;
    }
    pass("R11_APPROVAL_POLICY");
    return commit(r);
}

bool DecisionEngine::transition(const std::string& id, ActionStatus from, ActionStatus to) {
    auto it = actions_.find(id);
    if (it == actions_.end() || it->second.status != from) return false;
    it->second.status = to;
    return true;
}

bool DecisionEngine::humanDecision(const std::string& id, bool approved) {
    return transition(id, ActionStatus::AWAITING_HUMAN, approved ? ActionStatus::AUTHORIZED : ActionStatus::DENIED);
}
bool DecisionEngine::markExecuting(const std::string& id) { return transition(id, ActionStatus::AUTHORIZED, ActionStatus::EXECUTING); }
bool DecisionEngine::markExecuted(const std::string& id, bool ok) {
    return transition(id, ActionStatus::EXECUTING, ok ? ActionStatus::COMPLETED : ActionStatus::FAILED);
}
bool DecisionEngine::markVerifying(const std::string& id) { return transition(id, ActionStatus::COMPLETED, ActionStatus::VERIFYING); }
bool DecisionEngine::reportOutcome(const std::string& id, bool resolved) {
    bool ok = transition(id, ActionStatus::VERIFYING, resolved ? ActionStatus::SUCCESS : ActionStatus::UNRESOLVED);
    if (ok && !resolved) investigations_[actions_.at(id).proposal.investigation_id].had_unresolved = true;
    return ok;
}
bool DecisionEngine::expire(const std::string& id) {
    auto it = actions_.find(id);
    if (it == actions_.end()) return false;
    auto s = it->second.status;
    if (s == ActionStatus::AWAITING_HUMAN || s == ActionStatus::AUTHORIZED) { it->second.status = ActionStatus::EXPIRED; return true; }
    return false;
}
ActionStatus DecisionEngine::status(const std::string& id) const {
    auto it = actions_.find(id);
    return it == actions_.end() ? ActionStatus::CANCELLED : it->second.status;
}
int DecisionEngine::operationalAttempts(const std::string& inv) const {
    auto it = investigations_.find(inv);
    return it == investigations_.end() ? 0 : it->second.operational_attempts;
}

}  // namespace mineops
