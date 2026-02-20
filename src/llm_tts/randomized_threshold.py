"""An implementation of a randomized threshold.
"""
import numpy as np


class RandomizedThreshold:
    """A randomized threshold that behaves like a float in comparisons.

    For comparisons `randomized_threshold >= num`:
    - Always returns True if `lower_threshold >= num`;
    - Always returns False if `upper_threshold <= num`;
    - Randomly returns True with probability alpha if `lower_threshold < num < upper_threshold`
    """

    def __init__(
        self,
        lower_threshold: float,
        upper_threshold: float,
        *,
        alpha: float = 0.5,
        seed: int = 42,
    ):
        """Initialize the randomized threshold.

        Parameters
        ----------
        lower_threshold : float
            The lower threshold value. Values below this always pass.
        upper_threshold : float
            The upper threshold value. Values above this never pass.
        alpha : float
            The probability of returning True for values between thresholds (0.0 to 1.0).
        seed : int
            Random seed for reproducibility.
        """
        self.lower_threshold = lower_threshold
        self.upper_threshold = upper_threshold
        self.alpha = alpha
        self._rng = np.random.default_rng(seed)

    def __repr__(self) -> str:
        """Return a string representation of the randomized threshold.
        """
        return (
            f"RandomizedThreshold(lower_threshold={self.lower_threshold}, "
            f"upper_threshold={self.upper_threshold}, alpha={self.alpha})"
        )

    def __str__(self) -> str:
        """Return a pretty and human-readable string representation."""
        return f"[{self.lower_threshold}, {self.upper_threshold}, alpha={self.alpha}]"

    def __eq__(self, other) -> bool:
        """Check equality with another RandomizedThreshold object.

        Parameters
        ----------
        other : object
            The other object to compare with.

        Returns
        -------
        bool
            True if both objects have the same threshold parameters.
        """
        if not isinstance(other, RandomizedThreshold):
            return NotImplemented
        return (
            self.lower_threshold,
            self.upper_threshold,
            self.alpha,
        ) == (
            other.lower_threshold,
            other.upper_threshold,
            other.alpha,
        )

    def __hash__(self) -> int:
        """Return hash value for use as dictionary key.

        Returns
        -------
        int
            Hash value based on threshold parameters.
        """
        return hash((self.lower_threshold, self.upper_threshold, self.alpha))

    def __ge__(self, other: float) -> bool:
        """Implement >= comparison: RandomizedThreshold >= other."""
        # RandomizedThreshold >= other means other does NOT pass our threshold test
        return not self._passes_threshold_test(other)

    def __le__(self, other: float) -> bool:
        """Implement <= comparison: RandomizedThreshold <= other."""
        # RandomizedThreshold <= other is equivalent to other >= RandomizedThreshold
        # This means: does other pass our threshold test?
        return self._passes_threshold_test(other)

    def __gt__(self, other: float) -> bool:
        """Implement > comparison: RandomizedThreshold > other."""
        # RandomizedThreshold > other means other does NOT pass our threshold test
        return not self._passes_threshold_test(other)

    def __lt__(self, other: float) -> bool:
        """Implement < comparison: RandomizedThreshold < other."""
        # RandomizedThreshold < other means other passes our threshold test
        return self._passes_threshold_test(other)

    def __rge__(self, other: float) -> bool:
        """Implement reverse >= comparison: other >= RandomizedThreshold.

        This is the key method needed for rejection sampling where we have:
        verifier_scores >= threshold
        """
        # other >= RandomizedThreshold: does the score pass our threshold test?
        return self._passes_threshold_test(other)

    def __rle__(self, other: float) -> bool:
        """Implement reverse <= comparison: other <= RandomizedThreshold."""
        # other <= RandomizedThreshold: does the score NOT pass our threshold test?
        return not self._passes_threshold_test(other)

    def __rgt__(self, other: float) -> bool:
        """Implement reverse > comparison: other > RandomizedThreshold."""
        # other > RandomizedThreshold: does the score pass our threshold test?
        return self._passes_threshold_test(other)

    def __rlt__(self, other: float) -> bool:
        """Implement reverse < comparison: other < RandomizedThreshold."""
        # other < RandomizedThreshold: does the score NOT pass our threshold test?
        return not self._passes_threshold_test(other)

    def _passes_threshold_test(self, score: float) -> bool:
        """Test if a given prediction score passes the randomized threshold.

        Parameters
        ----------
        score : float
            The score to test against the threshold.

        Returns
        -------
        bool
            True if the score passes the threshold test (score >= threshold).
        """
        if score >= self.upper_threshold:
            return True
        elif score < self.lower_threshold:
            return False
        else:
            # Between thresholds - return True with probability alpha
            return self._rng.random() < self.alpha
