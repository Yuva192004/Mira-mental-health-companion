from modules.module7_dialogue_policy import DialoguePolicyController

print("=" * 55)
print("  Module 7 — Dialogue Policy Controller Test")
print("=" * 55)

controller = DialoguePolicyController(
    min_turns=4,
    max_turns=15,
    escalation_threshold=0.85
)

# Simulate a realistic session with gradually increasing severity
# In the real system these scores come live from Module 6
simulated_turns = [
    {"severity": 0.20, "trend": "stable",     "dominant": "Text"},
    {"severity": 0.28, "trend": "increasing", "dominant": "Speech"},
    {"severity": 0.35, "trend": "increasing", "dominant": "Text"},
    {"severity": 0.52, "trend": "increasing", "dominant": "Text"},
    {"severity": 0.55, "trend": "stable",     "dominant": "Visual"},
    {"severity": 0.70, "trend": "increasing", "dominant": "Text"},
    {"severity": 0.72, "trend": "stable",     "dominant": "Text"},
    {"severity": 0.68, "trend": "decreasing", "dominant": "Speech"},
]

for sim in simulated_turns:
    turn = controller.next_turn(
        severity_score=sim["severity"],
        trend=sim["trend"],
        dominant_modality=sim["dominant"]
    )

    print(f"\nTurn {turn['turn']:02d} | "
          f"Severity: {turn['severity_score']:.2f} ({turn['severity_label']:8s}) | "
          f"Trend: {turn['trend']:10s} | "
          f"Dominant: {turn['dominant_modality']}")
    print(f"  Strategy : {turn['strategy']}")
    print(f"  Domain   : {turn['domain']} (depth {turn['depth']})")
    print(f"  Question : {turn['question']}")

    if turn["screening_complete"]:
        print("\n  [SCREENING COMPLETE]")
        break

# Session summary
print("\n" + "=" * 55)
print("  Session Summary")
print("=" * 55)
summary = controller.get_session_summary()
print(f"Total turns      : {summary['total_turns']}")
print(f"Avg severity     : {summary['avg_severity']}")
print(f"Max severity     : {summary['max_severity']}")
print(f"Final label      : {summary['final_label']}")
print(f"Coverage complete: {summary['coverage_complete']}")
print(f"Domains covered  : {summary['domains_covered']}")
print(f"Strategies used  : {summary['strategies_used']}")