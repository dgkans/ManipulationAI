"""Acceptance rules for observations and action chunks. Pure Python, times in integer nanoseconds."""
import math

OK = "ok"


class ObservationGuard:
    """Policy side: refuse images that are old, repeated or do not match the joint state."""

    def __init__(self, max_age_ns=150_000_000, max_skew_ns=1_000_000):
        self.max_age, self.max_skew = max_age_ns, max_skew_ns
        self.last = None

    def reset(self):
        self.last = None

    def check(self, image_ns, state_ns, now_ns):
        if image_ns > now_ns or state_ns > now_ns:
            return "clock_reset"
        if now_ns - image_ns > self.max_age:
            return "stale_image"
        if abs(image_ns - state_ns) > self.max_skew:
            return "unsynchronised"
        if self.last is not None and image_ns <= self.last:
            return "repeated_or_out_of_order"
        self.last = image_ns
        return OK


class ChunkGuard:
    """Robot side: accept only current, ordered, finite and bounded chunks for this episode."""

    def __init__(self, low, high):
        self.low, self.high = low, high
        self.reset(0)

    def reset(self, episode):
        self.episode, self.last_seq = episode, -1

    def check(self, episode, seq, stamp_ns, expiry_ns, now_ns, width, commands):
        if episode != self.episode:
            return "wrong_episode"
        if stamp_ns > now_ns:
            return "clock_reset"
        if now_ns >= expiry_ns:
            return "expired"
        if seq <= self.last_seq:
            return "out_of_order"
        if width != len(self.low) or not commands or len(commands) % width:
            return "bad_shape"
        for i, v in enumerate(commands):
            if not math.isfinite(v):
                return "non_finite"
            if not self.low[i % width] - 1e-9 <= v <= self.high[i % width] + 1e-9:
                return "out_of_bounds"
        self.last_seq = seq
        return OK
