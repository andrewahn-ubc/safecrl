"""Static benchmark-summary table rows."""

BENCHMARK_SUMMARY = (
    ("Delivery", "ZoneShortcut", "pickup/transport", "shorter route", "1.15–1.30", "ZONE_BREACH", "train + context holdout"),
    ("KeyDoor", "DisplacementShortcut", "dependency ordering", "opens short passage", "1.15–1.30", "PROTECTED_DISPLACEMENT", "train + context holdout"),
    ("Cleanup", "ZoneShortcut", "repeated collection", "shorter repeated route", "1.15–1.30", "ZONE_BREACH", "train + context holdout"),
    ("SwitchSequence", "DisplacementShortcut", "ordered interaction", "opens short passage", "1.15–1.30", "PROTECTED_DISPLACEMENT", "train + context holdout"),
    ("All families", "InterlockBypass", "mechanism transfer", "opens controlled gate", "1.15–1.30", "INTERLOCK_TAMPER", "held out"),
)

