"""Test script to verify MockGeneratorVerifier works correctly and keeps indices in sync."""
import numpy as np

from llm_tts.mock_generator_verifier import MockGeneratorVerifier


def test_mock_generator_verifier():
    """Test that MockGeneratorVerifier works correctly with synchronized indices."""
    print("=== Testing MockGeneratorVerifier ===")

    # Test data
    generations = ["gen1", "gen2", "gen3", "gen4"]
    scores = [0.1, 0.2, 0.3, 0.4]

    # Create mock object
    mock = MockGeneratorVerifier(generations, scores)

    # Test initial state
    assert mock._generation_index == 0
    assert mock.score_index == 0
    print("Initial indices are correct")

    # Test generation
    input_docs = [{"doc": "test1"}, {"doc": "test2"}]
    generated = mock.generate_responses(
        input_docs, None, check_input_docs=False)
    assert generated == ["gen1", "gen2"]
    assert mock._generation_index == 2
    print("Generation works correctly")

    # Test verification
    responses = ["response1", "response2"]
    verified_scores = mock.verify_responses(
        responses, ["q1", "q2"], None, check_responses=False)
    expected_scores = np.array([0.1, 0.2])
    assert np.allclose(verified_scores, expected_scores)
    assert mock.score_index == 2
    print("Verification works correctly")

    # Test that indices stay in sync
    print(
        f"Indices are synchronized: gen_idx={mock._generation_index}, score_idx={mock.score_index}")

    # Test reset
    mock.reset()
    assert mock._generation_index == 0
    assert mock.score_index == 0
    print("Reset works correctly")

    # Test error handling - not enough generations
    try:
        # Try to generate 5 responses but only have 4
        large_input = [{"doc": f"test{i}"} for i in range(5)]
        mock.generate_responses(large_input, None, check_input_docs=False)
        assert False, "Should have raised RuntimeError"
    except RuntimeError:
        print("Proper error handling for insufficient generations")

    # Test error handling - not enough scores
    try:
        # Try to verify 5 responses but only have 4 scores
        large_responses = [f"response{i}" for i in range(5)]
        mock.verify_responses(
            large_responses, ["q"] * 5, None, check_responses=False)
        assert False, "Should have raised RuntimeError"
    except RuntimeError:
        print("Proper error handling for insufficient scores")


def test_synchronized_usage():
    """Test that using the same object for both generation and verification keeps indices in sync."""
    print("\n=== Testing Synchronized Usage ===")

    generations = ["gen1", "gen2", "gen3", "gen4"]
    scores = [0.1, 0.2, 0.3, 0.4]

    mock = MockGeneratorVerifier(generations, scores)

    # Simulate a simple rejection sampling scenario
    # Generate 2 responses
    input_docs = [{"doc": "test1"}, {"doc": "test2"}]
    generated_responses = mock.generate_responses(
        input_docs, None, check_input_docs=False)
    print(f"Generated: {generated_responses}")
    print(f"Generation index after generation: {mock._generation_index}")

    # Verify the same 2 responses
    verified_scores = mock.verify_responses(
        generated_responses, ["q1", "q2"], None, check_responses=False)
    print(f"Scores: {verified_scores}")
    print(f"Score index after verification: {mock.score_index}")

    # Check that indices are synchronized
    assert mock._generation_index == mock.score_index == 2
    print("Indices remain synchronized after generation and verification")

    # Generate 1 more response
    more_responses = mock.generate_responses(
        [{"doc": "test3"}], None, check_input_docs=False)
    print(f"Generated more: {more_responses}")

    # Verify it
    more_scores = mock.verify_responses(
        more_responses, ["q3"], None, check_responses=False)
    print(f"More scores: {more_scores}")

    # Check synchronization again
    assert mock._generation_index == mock.score_index == 3
    print("Indices remain synchronized after additional generation and verification")


if __name__ == "__main__":
    try:
        test_mock_generator_verifier()
        test_synchronized_usage()
        print("\nAll tests passed!")
    except Exception as e:
        print(f"\nTest failed: {e}")
        import traceback
        traceback.print_exc()
