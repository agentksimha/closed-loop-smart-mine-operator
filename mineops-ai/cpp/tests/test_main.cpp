// Minimal dependency-free test harness (swap for GoogleTest later if desired).
#include <cmath>
#include <functional>
#include <iostream>
#include <limits>
#include <string>
#include <vector>
#include "mineops/decision_engine.hpp"
#include "mineops/simulation.hpp"

using namespace mineops;

static int g_fail = 0, g_checks = 0;
#define CHECK(cond)                                                                       \
    do {                                                                                  \
        ++g_checks;                                                                       \
        if (!(cond)) { ++g_fail; std::cerr << "  FAIL " << __FILE__ << ":" << __LINE__ << "  " #cond "\n"; } \
    } while (0)
#define CHECK_NEAR(a, b, tol)                                                              \
    do {                                                                                   \
        ++g_checks;                                                                        \
        if (std::fabs((a) - (b)) > (tol)) { ++g_fail; std::cerr << "  FAIL " << __FILE__ << ":" << __LINE__ << "  " #a "=" << (a) << " vs " #b "=" << (b) << " tol " << (tol) << "\n"; } \
    } while (0)

static std::vector<std::pair<std::string, std::function<void()>>>& registry() {
    static std::vector<std::pair<std::string, std::function<void()>>> r;
    return r;
}
struct Reg { Reg(const char* n, std::function<void()> f) { registry().push_back({n, f}); } };
#define TEST(name) static void name(); static Reg reg_##name(#name, name); static void name()

// ---------------------------------------------------------------- twin
static Simulation runNormal(std::uint64_t seed, double throttle, double secs) {
    Simulation s(seed);
    Environment e;
    s.configure(e, throttle);
    s.step(secs);
    return s;
}

TEST(normal_operation_is_in_expected_band) {
    auto s = runNormal(1, 0.85, 1500);
    double tc = s.truck().state().tc;
    CHECK(tc > 80.0 && tc < 95.0);
    CHECK(s.latest().state == "RUNNING");
    CHECK(s.latest().speed_ms > 3.0 && s.latest().speed_ms < 10.0);
}

TEST(steady_state_matches_nominal_model_and_energy_balance) {
    auto s = runNormal(2, 0.85, 2500);
    const auto& st = s.truck().state();
    double nominal = nominalSteadyCoolantC(s.truck(), s.controller().config(), 0.85, 30.0);
    CHECK_NEAR(st.tc, nominal, 1.5);
    const auto& p = s.truck().params();
    double q = p.q_rated_w * (p.idle_heat_frac + (1 - p.idle_heat_frac) * 0.85);
    double ua = p.ua0_w_per_k * (0.6 + 0.4 * st.fan);
    CHECK(std::fabs(q - ua * (st.tc - 30.0)) / q < 0.03);
}

TEST(simulation_is_deterministic_for_same_seed) {
    auto a = runNormal(7, 0.8, 120), b = runNormal(7, 0.8, 120), c = runNormal(8, 0.8, 120);
    CHECK(a.latest().coolant_c == b.latest().coolant_c);
    CHECK(a.latest().oil_kpa == b.latest().oil_kpa);
    CHECK(a.latest().coolant_c != c.latest().coolant_c);  // different noise seed
}

TEST(cooling_degradation_raises_true_temperature) {
    Simulation s(3);
    s.configure(Environment{}, 0.85);
    s.step(900);
    double before = s.truck().state().tc;
    s.inject(FaultSpec{FaultType::CoolingDegradation, 0.35, 0.0, 60.0});
    s.step(900);
    CHECK(s.truck().state().tc > before + 8.0);
    CHECK(s.latest().state != "TRIPPED");
}

TEST(load_reduction_lowers_temperature_under_cooling_fault) {
    Simulation s(4);
    s.configure(Environment{}, 0.85);
    s.inject(FaultSpec{FaultType::CoolingDegradation, 0.35, 0.0, 30.0});
    s.step(1200);
    double hot = s.truck().state().tc;
    s.requestLoadLimit(0.65);
    s.step(900);
    CHECK(s.truck().state().tc < hot - 5.0);
    CHECK(s.latest().load_applied <= 0.65 + 1e-6);
}

TEST(sensor_drift_biases_measurement_not_physics) {
    Simulation s(5);
    s.configure(Environment{}, 0.85);
    s.step(1500);
    double true_before = s.truck().state().tc;
    s.inject(FaultSpec{FaultType::CoolantSensorDrift, 0.8, 0.0, 30.0});
    s.step(300);
    // measured temperature rises ~20 C, but physics is only affected through the fan reacting to the biased signal
    CHECK(s.latest().coolant_c > true_before + 12.0);
    CHECK(std::fabs(s.latest().oil_kpa - s.truck().state().po) < 10.0);
}

TEST(protection_trips_on_severe_overheat_and_latches) {
    Simulation s(6);
    s.configure(Environment{}, 1.0);
    s.inject(FaultSpec{FaultType::CoolingDegradation, 0.9, 0.0, 10.0});
    s.step(1500);
    CHECK(s.latest().state == "TRIPPED");
    CHECK(s.latest().load_applied == 0.0);
    s.resetTrip();
    s.step(1);
    CHECK(s.latest().state != "TRIPPED" || s.latest().coolant_c >= 112.0);
}

TEST(load_limit_is_rate_limited_and_saturated) {
    LowLevelController c;
    Telemetry m;
    m.coolant_c = 80;
    CHECK_NEAR(c.requestLoadLimit(0.1), c.config().min_load_limit, 1e-12);
    c.requestLoadLimit(0.5);
    ControlOutput o;
    for (int i = 0; i < 500; ++i) o = c.update(0.01, 1.0, m);   // 5 s
    CHECK_NEAR(o.load_limit, 0.75, 0.02);
}

TEST(invalid_sensor_data_fails_safe_to_derate) {
    LowLevelController c;
    Telemetry m;
    m.coolant_c = 80;
    m.valid = false;
    auto o = c.update(0.01, 1.0, m);
    CHECK(o.state == "DERATED");
    CHECK(o.load_applied <= c.config().derate_limit + 1e-9);
}

// ---------------------------------------------------------------- decision engine
static MachineSnapshot goodSnap(double now = 1000.0) {
    MachineSnapshot s;
    s.machine_id = "HAUL_TRUCK_001";
    s.now_s = now;
    s.telemetry_t = now - 1.0;
    s.sensors_valid = true;
    s.state = "RUNNING";
    s.load_limit = 1.0;
    s.coolant_c = 100.0;
    s.oil_kpa = 380.0;
    return s;
}
static ActionProposal reduce(const std::string& id, double lim, const std::string& inv = "INV_1") {
    ActionProposal a;
    a.action_id = id; a.investigation_id = inv; a.machine_id = "HAUL_TRUCK_001"; a.action_type = "REDUCE_LOAD";
    a.params["load_limit"] = lim;
    return a;
}
static bool traceHas(const DecisionResult& r, const std::string& needle) {
    for (auto& t : r.rule_trace) if (t == needle) return true;
    return false;
}

TEST(rejects_invalid_load_limits) {
    for (double v : std::vector<double>{1.5, -0.2, 0.39, std::nan(""), std::numeric_limits<double>::infinity()}) {
        DecisionEngine e;
        auto r = e.validate(reduce("A", v), goodSnap());
        CHECK(r.decision == Decision::REJECTED);
        CHECK(traceHas(r, "R05_PARAMS:FAIL"));
    }
}

TEST(rejects_wrong_or_unregistered_machine) {
    DecisionEngine e;
    auto a = reduce("A", 0.9);
    a.machine_id = "HAUL_TRUCK_999";
    CHECK(e.validate(a, goodSnap()).decision == Decision::REJECTED);
    DecisionEngine e2;
    auto b = reduce("B", 0.9);
    auto s = goodSnap();
    s.machine_id = "HAUL_TRUCK_001";
    EngineConfig cfg; cfg.registered_machines = {"HAUL_TRUCK_001", "SHOVEL_001"};
    DecisionEngine e3(cfg);
    b.machine_id = "SHOVEL_001";   // registered, but snapshot is for the truck
    auto r = e3.validate(b, s);
    CHECK(r.decision == Decision::REJECTED && traceHas(r, "R03_MACHINE_REGISTERED:FAIL"));
}

TEST(stale_or_invalid_telemetry_blocks_operational_but_not_advisory) {
    DecisionEngine e;
    auto s = goodSnap();
    s.telemetry_t = s.now_s - 30.0;
    CHECK(e.validate(reduce("A", 0.9), s).decision == Decision::REJECTED);
    auto s2 = goodSnap(); s2.sensors_valid = false;
    CHECK(e.validate(reduce("B", 0.9), s2).decision == Decision::REJECTED);
    auto s3 = goodSnap(); s3.coolant_c = 999.0;
    CHECK(e.validate(reduce("C", 0.9), s3).decision == Decision::REJECTED);
    ActionProposal adv; adv.action_id = "D"; adv.investigation_id = "INV_1"; adv.machine_id = "HAUL_TRUCK_001";
    adv.action_type = "RECOMMEND_INSPECTION";
    auto r = e.validate(adv, s2);
    CHECK(r.decision == Decision::APPROVED && r.requires_human_review);
}

TEST(tripped_interlock_blocks_operational) {
    DecisionEngine e;
    auto s = goodSnap(); s.state = "TRIPPED";
    auto r = e.validate(reduce("A", 0.9), s);
    CHECK(r.decision == Decision::REJECTED && traceHas(r, "R07_INTERLOCK:FAIL"));
}

TEST(duplicate_action_id_is_rejected_and_does_not_overwrite) {
    DecisionEngine e;
    CHECK(e.validate(reduce("A", 0.9), goodSnap()).decision == Decision::APPROVED);
    auto r = e.validate(reduce("A", 0.9), goodSnap(2000));
    CHECK(r.decision == Decision::REJECTED && traceHas(r, "R01_ACTION_ID:FAIL"));
    CHECK(e.status("A") == ActionStatus::AUTHORIZED);
}

TEST(malformed_proposals_rejected) {
    DecisionEngine e;
    auto a = reduce("A", 0.9); a.investigation_id = "";
    CHECK(e.validate(a, goodSnap()).decision == Decision::REJECTED);
    auto b = reduce("B", 0.9); b.action_type = "FORMAT_DISK";
    CHECK(e.validate(b, goodSnap()).decision == Decision::REJECTED);
    auto c = reduce("C", 0.9); c.params["pid_kp"] = 50.0;
    CHECK(e.validate(c, goodSnap()).decision == Decision::REJECTED);
    auto d = reduce("D", 0.9); d.params.clear();
    CHECK(e.validate(d, goodSnap()).decision == Decision::REJECTED);
    auto f = reduce("F", 1.0);     // not a reduction
    CHECK(e.validate(f, goodSnap()).decision == Decision::REJECTED);
}

TEST(approval_policy_small_vs_large_reduction) {
    DecisionEngine e;
    auto small = e.validate(reduce("A", 0.85), goodSnap());
    CHECK(small.decision == Decision::APPROVED && small.status == ActionStatus::AUTHORIZED);
    DecisionEngine e2;
    auto big = e2.validate(reduce("B", 0.6), goodSnap());
    CHECK(big.decision == Decision::HUMAN_APPROVAL_REQUIRED && big.status == ActionStatus::AWAITING_HUMAN);
    ActionProposal sd; sd.action_id = "S"; sd.investigation_id = "I2"; sd.machine_id = "HAUL_TRUCK_001"; sd.action_type = "INITIATE_SIMULATED_SHUTDOWN";
    CHECK(e2.validate(sd, goodSnap()).decision == Decision::HUMAN_APPROVAL_REQUIRED);
}

TEST(overlapping_actions_and_cooldown_are_rejected) {
    DecisionEngine e;
    CHECK(e.validate(reduce("A", 0.6), goodSnap(1000)).decision == Decision::HUMAN_APPROVAL_REQUIRED);
    auto r = e.validate(reduce("B", 0.5), goodSnap(1100));
    CHECK(r.decision == Decision::REJECTED && traceHas(r, "R08_NO_OVERLAP:FAIL"));
    // finish A successfully, then try again inside cooldown
    CHECK(e.humanDecision("A", true) && e.markExecuting("A") && e.markExecuted("A", true) && e.markVerifying("A") && e.reportOutcome("A", true));
    auto r2 = e.validate(reduce("C", 0.5), goodSnap(1020));
    CHECK(r2.decision == Decision::REJECTED && traceHas(r2, "R10_COOLDOWN:FAIL"));
    CHECK(e.validate(reduce("D", 0.5), goodSnap(1100)).decision != Decision::REJECTED);
}

TEST(unresolved_outcome_forces_human_and_budget_escalates) {
    DecisionEngine e;
    double now = 1000.0, lim = 1.0;
    auto run_attempt = [&](const std::string& id, bool expect_human) {
        auto s = goodSnap(now); s.load_limit = lim;
        lim -= 0.1;
        auto r = e.validate(reduce(id, lim), s);
        CHECK((r.decision == Decision::HUMAN_APPROVAL_REQUIRED) == expect_human);
        if (r.decision == Decision::HUMAN_APPROVAL_REQUIRED) CHECK(e.humanDecision(id, true));
        CHECK(e.markExecuting(id) && e.markExecuted(id, true) && e.markVerifying(id) && e.reportOutcome(id, false));
        now += 200;
    };
    run_attempt("A1", false);   // small, first attempt: auto
    run_attempt("A2", true);    // after an unresolved attempt: human required
    run_attempt("A3", true);
    auto s = goodSnap(now); s.load_limit = lim;
    auto r = e.validate(reduce("A4", lim - 0.1), s);
    CHECK(r.decision == Decision::REJECTED && r.escalate && traceHas(r, "R09_ATTEMPT_BUDGET:FAIL"));
}

TEST(lifecycle_rejects_illegal_transitions) {
    DecisionEngine e;
    e.validate(reduce("A", 0.9), goodSnap());          // AUTHORIZED (auto)
    CHECK(!e.humanDecision("A", true));                 // not awaiting human
    CHECK(!e.markVerifying("A"));                       // must execute first
    CHECK(e.markExecuting("A"));
    CHECK(!e.markExecuting("A"));
    CHECK(!e.reportOutcome("A", true));
    CHECK(!e.markExecuting("NOPE"));
    e.validate(reduce("B", 0.5, "INV_9"), goodSnap(5000));
    CHECK(e.humanDecision("B", false) && e.status("B") == ActionStatus::DENIED);
    CHECK(!e.markExecuting("B"));
}

TEST(decision_engine_is_deterministic) {
    auto run = [] {
        DecisionEngine e;
        std::vector<std::string> out;
        for (auto& r : {e.validate(reduce("A", 0.6), goodSnap(1000)), e.validate(reduce("B", 0.5), goodSnap(1010))})
            for (auto& t : r.rule_trace) out.push_back(t);
        return out;
    };
    CHECK(run() == run());
}

int main() {
    for (auto& [name, fn] : registry()) {
        int before = g_fail;
        fn();
        std::cout << (g_fail == before ? "[ OK ] " : "[FAIL] ") << name << "\n";
    }
    std::cout << g_checks << " checks, " << g_fail << " failures\n";
    return g_fail == 0 ? 0 : 1;
}
