"""Codebook-defined feature families used by notebooks 02–05."""
CONTROLS = ["SQ1", "SQ2", "SQ7", "age", "months_in_korea_log1p"]
NOMINAL = ["SQ1", "SQ2", "SQ7", "SQ5", "SQ6", "DQ1", "DQ2", "DQ3", "DQ4_2"]
ORDINAL = (
    [f"Q19_{i}" for i in range(1, 5)]
    + [f"Q20_{i}" for i in range(1, 5)]
    + ["DQ4_1", "Q15"]
    + [f"Q6_{i}" for i in range(1, 13)]
    + [f"Q24_{i}" for i in range(1, 6)]
)
NUMERIC = ["age", "months_in_korea_log1p", "korean_proficiency_10", "SQ6_1_log1p", "SQ6_2_log1p"]
FAMILIES = {
    "Controls": CONTROLS,
    "Language": CONTROLS + [f"Q19_{i}" for i in range(1, 5)] + [f"Q20_{i}" for i in range(1, 5)] + ["korean_proficiency_10"],
    "Economic": CONTROLS + ["SQ5", "SQ6", "DQ1", "DQ2", "DQ3", "DQ4_1", "DQ4_2", "SQ6_1_log1p", "SQ6_2_log1p"],
    "Health": CONTROLS + ["Q15"] + [f"Q6_{i}" for i in range(1, 13)] + [f"Q24_{i}" for i in range(1, 6)],
    "Integrated": NOMINAL + ORDINAL + NUMERIC,
}


def feature_types(features):
    """Preserve the same nominal / ordinal / numeric representation as the notebooks."""
    return (
        [f for f in features if f in NOMINAL],
        [f for f in features if f in ORDINAL],
        [f for f in features if f in NUMERIC],
    )
