# Multi-shot stage only. Replace single-shot terms, never add both.
START_AFTER = 19979
OBS_DIM = 245
LAUNCH_PRODUCT_WEIGHT = 0.0
DURATION_PER_SECOND = 1.0

def duration_s(contact, failed, dt):
    # Apply every active step, including recovery and waiting. No per-shot reset.
    return DURATION_PER_SECOND * dt * (contact.any(1) & ~failed)

def swing_guidance(had_hit, *terms):
    # had_hit is the per-court latch BEFORE processing contact on this step.
    # Only shape the swing. Outcome events and recovery are scored separately.
    return tuple(term.masked_fill(had_hit, 0.) for term in terms)
