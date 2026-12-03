#pragma once
#include <map>
#include <set>
#include <string>
#include <vector>

namespace mineops {

enum class Decision { APPROVED, REJECTED, HUMAN_APPROVAL_REQUIRED };
enum class ActionClass { INFORMATIONAL, ADVISORY, OPERATIONAL, UNKNOWN };
enum class ActionStatus {
    PROPOSED, VALIDATING, REJECTED, AWAITING_HUMAN, DENIED, AUTHORIZED, EXECUTING, FAILED,
    COMPLETED, VERIFYING, SUCCESS, UNRESOLVED, EXPIRED, CANCELLED, SUPERSEDED
};

std::string toString(Decision d);
std::string toString(ActionClass c);
std::string toString(ActionStatus s);

// Typed proposal: only the parameters an action type is allowed to carry.
struct ActionProposal {
    std::string action_id, investigation_id, machine_id, action_type;
    std::map<std::string, double> params;   // REDUCE_LOAD -> {"load_limit"}
};

// Snapshot of what the twin currently reports, supplied by the caller for every validation.
struct MachineSnapshot {
    std::string machine_id;
    double now_s = 0.0;            // current simulation time
    double telemetry_t = 0.0;      // timestamp of newest telemetry sample
    bool sensors_valid = true;
    std::string state = "RUNNING"; // RUNNING | DERATED | TRIPPED
    double load_limit = 1.0;       // limit currently in force
    double coolant_c = 0.0, oil_kpa = 0.0;
};

struct EngineConfig {
    std::set<std::string> registered_machines{"HAUL_TRUCK_001"};
    double max_telemetry_age_s = 5.0;
    double min_load_limit = 0.4;
    double auto_authorise_max_reduction = 0.20;  // larger reductions need a human
    int max_operational_attempts = 3;
    double cooldown_s = 60.0;
    // plausibility window for "impossible reading" rejection (not equipment limits)
    double coolant_min_c = -20.0, coolant_max_c = 200.0, oil_min_kpa = 0.0, oil_max_kpa = 1500.0;
};

struct DecisionResult {
    Decision decision = Decision::REJECTED;
    ActionClass action_class = ActionClass::UNKNOWN;
    ActionStatus status = ActionStatus::REJECTED;
    bool requires_human_review = false;
    bool escalate = false;                    // true when retry budget is exhausted
    std::vector<std::string> rule_trace;      // rules evaluated, in order, e.g. "R05_TELEMETRY_FRESH:PASS"
    std::vector<std::string> reasons;         // human-readable rejection / approval reasons
};

// Deterministic supervisory policy engine. No network, no LLM, no randomness.
class DecisionEngine {
public:
    explicit DecisionEngine(EngineConfig c = {}) : cfg_(std::move(c)) {}

    DecisionResult validate(const ActionProposal& a, const MachineSnapshot& s);

    // Lifecycle transitions. Each returns false (and changes nothing) if the transition is illegal.
    bool humanDecision(const std::string& action_id, bool approved);
    bool markExecuting(const std::string& action_id);
    bool markExecuted(const std::string& action_id, bool ok);
    bool markVerifying(const std::string& action_id);
    bool reportOutcome(const std::string& action_id, bool resolved);
    bool expire(const std::string& action_id);

    ActionStatus status(const std::string& action_id) const;
    bool known(const std::string& action_id) const { return actions_.count(action_id) > 0; }
    int operationalAttempts(const std::string& investigation_id) const;
    const EngineConfig& config() const { return cfg_; }

    static ActionClass classify(const std::string& action_type);

private:
    struct Record {
        ActionProposal proposal;
        ActionStatus status = ActionStatus::PROPOSED;
        ActionClass cls = ActionClass::UNKNOWN;
        double created_s = 0.0;
    };
    struct Investigation {
        int operational_attempts = 0;
        double last_operational_s = -1e18;
        bool had_unresolved = false;
        std::string last_action_id;
    };
    bool transition(const std::string& id, ActionStatus from, ActionStatus to);

    EngineConfig cfg_;
    std::map<std::string, Record> actions_;
    std::map<std::string, Investigation> investigations_;
};

}  // namespace mineops
