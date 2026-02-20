"""Test script to verify RandomizedThreshold works correctly with various comparison scenarios."""

from llm_tts.randomized_threshold import RandomizedThreshold


def test_basic_initialization():
    """Test that RandomizedThreshold initializes correctly."""
    print("=== Testing Basic Initialization ===")

    # Test valid initialization
    threshold = RandomizedThreshold(
        lower_threshold=0.5,
        upper_threshold=0.9,
        alpha=0.6,
        seed=42
    )

    assert threshold.lower_threshold == 0.5
    assert threshold.upper_threshold == 0.9
    assert threshold.alpha == 0.6
    print("Basic initialization works correctly")

    # Test string representation
    repr_str = repr(threshold)
    expected = "RandomizedThreshold(lower_threshold=0.5, upper_threshold=0.9, alpha=0.6)"
    assert repr_str == expected
    print("String representation works correctly")


def test_deterministic_comparisons():
    """Test comparisons that should always be deterministic."""
    print("\n=== Testing Deterministic Comparisons ===")

    threshold = RandomizedThreshold(
        lower_threshold=0.5,
        upper_threshold=0.9,
        alpha=0.6,
        seed=42
    )

    # Test values below lower_threshold (should always fail)
    assert not (0.3 >= threshold)
    assert not (0.4 >= threshold)
    assert not (0.49 >= threshold)
    print("Values below lower_threshold always fail")

    # Test values at/above upper_threshold (should always pass)
    assert 0.9 >= threshold
    assert 0.95 >= threshold
    assert 1.0 >= threshold
    print("Values at/above upper_threshold always pass")

    # Test edge cases
    # Exactly at lower_threshold should fail (< not <=)
    assert not (0.5 >= threshold)
    assert 0.9 >= threshold  # Exactly at upper_threshold should pass
    print("Edge cases work correctly")


def test_probabilistic_behavior():
    """Test the probabilistic behavior between thresholds."""
    print("\n=== Testing Probabilistic Behavior ===")

    # Create threshold with known parameters for testing
    _ = RandomizedThreshold(
        lower_threshold=0.5,
        upper_threshold=0.9,
        alpha=0.7,  # 70% chance of acceptance
        seed=42
    )

    # Test a value between thresholds multiple times
    test_value = 0.7
    results = []

    # Run 100 tests to get statistical behavior
    for i in range(100):
        # Create new threshold with different seed each time
        test_threshold = RandomizedThreshold(
            lower_threshold=0.5,
            upper_threshold=0.9,
            alpha=0.7,
            seed=i
        )
        results.append(test_value >= test_threshold)

    # Check that we get some True and some False results
    true_count = sum(results)
    false_count = len(results) - true_count

    assert true_count > 0, "Should have some True results"
    assert false_count > 0, "Should have some False results"

    # Check that the proportion is roughly correct (within reasonable bounds)
    acceptance_rate = true_count / len(results)
    # Allow for some statistical variation (+-10%)
    assert 0.6 < acceptance_rate < 0.8, f"Acceptance rate {acceptance_rate} should be roughly 0.7"

    print(
        f"Probabilistic behavior works: {true_count}/{len(results)} = {acceptance_rate:.2f} acceptance rate")


def test_all_comparison_operators():
    """Test all comparison operators work correctly."""
    print("\n=== Testing All Comparison Operators ===")

    threshold = RandomizedThreshold(
        lower_threshold=0.5,
        upper_threshold=0.9,
        alpha=0.0,  # Never accept between thresholds for deterministic testing
        seed=42
    )

    # Test all operators with value below threshold
    low_value = 0.3
    assert not (low_value >= threshold)  # __rge__
    assert low_value < threshold         # __rlt__
    assert low_value <= threshold        # __rle__
    assert not (low_value > threshold)   # __rgt__
    print("All operators work correctly for values below threshold")

    # Test all operators with value above threshold
    high_value = 0.95
    assert high_value >= threshold       # __rge__
    assert not (high_value < threshold)  # __rlt__
    assert not (high_value <= threshold)  # __rle__
    assert high_value > threshold        # __rgt__
    print("All operators work correctly for values above threshold")

    # Test RandomizedThreshold compared to float (not just float compared to RandomizedThreshold)
    assert not (threshold >= 0.95)       # __ge__
    assert threshold < 0.95              # __lt__
    assert threshold <= 0.95             # __le__
    assert not (threshold > 0.95)        # __gt__
    print("RandomizedThreshold comparison operators work correctly")


def test_reproducibility_with_seeds():
    """Test that using the same seed produces reproducible results."""
    print("\n=== Testing Reproducibility ===")

    # Create two thresholds with same seed
    threshold1 = RandomizedThreshold(
        lower_threshold=0.5,
        upper_threshold=0.9,
        alpha=0.6,
        seed=42
    )

    threshold2 = RandomizedThreshold(
        lower_threshold=0.5,
        upper_threshold=0.9,
        alpha=0.6,
        seed=42
    )

    # Test the same value between thresholds
    test_value = 0.7

    # Should get same result with same seed
    result1 = test_value >= threshold1
    result2 = test_value >= threshold2

    assert result1 == result2, "Same seed should produce same result"
    print("Reproducibility with same seed works correctly")

    # Multiple comparisons to see if we get different patterns
    results_42 = []
    results_123 = []

    for _ in range(5):
        threshold_42 = RandomizedThreshold(0.5, 0.9, alpha=0.6, seed=42)
        threshold_123 = RandomizedThreshold(0.5, 0.9, alpha=0.6, seed=123)
        results_42.append(test_value >= threshold_42)
        results_123.append(test_value >= threshold_123)

    # Results should be consistent within each seed but likely different between seeds
    assert all(r == results_42[0]
               for r in results_42), "Same seed should be consistent"
    assert all(r == results_123[0]
               for r in results_123), "Same seed should be consistent"
    print("Seed consistency verified")


def test_integration_with_rejection_sampling():
    """Test that RandomizedThreshold works correctly in a rejection sampling context."""
    print("\n=== Testing Integration with Rejection Sampling ===")

    # Import MockGeneratorVerifier and RejectionSamplingModel for integration test
    from llm_tts.mock_generator_verifier import MockGeneratorVerifier
    from llm_tts.rejection_sampling import RejectionSamplingModel

    # Create mock data
    generations = [
        "Low quality response",      # score: 0.3
        "Medium quality response",   # score: 0.7
        "High quality response",     # score: 0.95
    ]
    scores = [0.3, 0.7, 0.95]
    test_docs = [{"question": "test", "answer": "answer"}] * len(generations)

    mock = MockGeneratorVerifier(
        generations=generations,
        verifier_scores=scores,
        test_docs=test_docs
    )

    # Create randomized threshold that should accept 0.95 always, reject 0.3 always,
    # and probabilistically accept 0.7
    randomized_threshold = RandomizedThreshold(
        lower_threshold=0.5,
        upper_threshold=0.9,
        alpha=0.0,  # Never accept between thresholds for deterministic test
        seed=42
    )

    # Create rejection sampling model
    model = RejectionSamplingModel(
        generator=mock,
        verifier=mock,
        verifier_threshold=randomized_threshold,
    )

    # Create dummy task
    class DummyTask:
        def process_results(self, doc, results):
            return {"exact_match": True}

    task = DummyTask()
    test_doc = {"question": "test", "answer": "answer"}

    # Generate response - should get the high quality one (0.95)
    responses = model.generate_responses([test_doc], task)

    # Check that we got the high quality response
    assert responses[0] == "High quality response"

    # Check the number of generations needed
    last_entry = model._history[-1]
    num_generations = last_entry['num_generations']
    assert num_generations == 3, f"Expected 3 generations, got {num_generations}"

    print("Integration with rejection sampling works correctly")


def test_edge_cases():
    """Test edge cases and boundary conditions."""
    print("\n=== Testing Edge Cases ===")

    # Test with alpha = 0 (never accept between thresholds)
    threshold_zero = RandomizedThreshold(
        lower_threshold=0.5,
        upper_threshold=0.9,
        alpha=0.0,
        seed=42
    )

    # Value between thresholds should always fail
    for _ in range(10):
        assert not (0.7 >= threshold_zero)
    print("Alpha = 0.0 works correctly (never accepts)")

    # Test with alpha = 1 (always accept between thresholds)
    threshold_one = RandomizedThreshold(
        lower_threshold=0.5,
        upper_threshold=0.9,
        alpha=1.0,
        seed=42
    )

    # Value between thresholds should always pass
    for _ in range(10):
        assert 0.7 >= threshold_one
    print("Alpha = 1.0 works correctly (always accepts)")

    # Test with very close thresholds
    threshold_close = RandomizedThreshold(
        lower_threshold=0.7,
        upper_threshold=0.701,
        alpha=0.5,
        seed=42
    )

    # Values outside the narrow range should behave deterministically
    assert not (0.69 >= threshold_close)
    assert 0.71 >= threshold_close
    print("Very close thresholds work correctly")


if __name__ == "__main__":
    try:
        test_basic_initialization()
        test_deterministic_comparisons()
        test_probabilistic_behavior()
        test_all_comparison_operators()
        test_reproducibility_with_seeds()
        test_integration_with_rejection_sampling()
        test_edge_cases()
        print("\nAll RandomizedThreshold tests passed!")
    except Exception as e:
        print(f"\nTest failed: {e}")
        import sys
        import traceback
        traceback.print_exc()
        sys.exit(1)
