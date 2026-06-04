PHASES = ["AD", "HB", "TP", "KD", "HD", "IM", "FT"]

PHASE_OUTPUTS = [
    "forwardLean",
    "weightTransfer",
    "bodyTilt",
    "headPosition",
    "releasePoint",
    "rotationDiff",
    "rightHip",
    "leftHip",
    "rightKnee",
    "leftKnee",
    "shoulderRotation",
    "hipRotation",
]

SINGLE_OUTPUTS = [
    "chickenWing_ft",
    "rhythm_adToTp",
    "rhythm_tpToIm",
]

OUTPUT_KEYS = (
    [f"{m}_{p.lower()}" for m in PHASE_OUTPUTS for p in PHASES]
    + SINGLE_OUTPUTS
)

NUM_OUTPUTS = len(OUTPUT_KEYS)  # 87

OUTPUT_RANGES = {
    "forwardLean":      (-30, 60),
    "weightTransfer":   (-50, 50),
    "bodyTilt":         (-30, 30),
    "headPosition":     (-30, 30),
    "releasePoint":     (-30, 30),
    "rotationDiff":     (-10, 70),
    "rightHip":         (-30, 30),
    "leftHip":          (-30, 30),
    "rightKnee":        (80, 180),
    "leftKnee":         (80, 180),
    "shoulderRotation": (-30, 120),
    "hipRotation":      (-20, 80),
    "chickenWing_ft":   (0, 180),
    "rhythm_adToTp":    (1, 300),
    "rhythm_tpToIm":    (1, 150),
}

IMAGE_SIZE = 224
NUM_PHASES = len(PHASES)
