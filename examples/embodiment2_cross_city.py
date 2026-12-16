"""Evaluate ten-shot NR embedding reconstruction on one synthetic track."""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from rid_fusion.meta_learner import simulate_meta_learning_demo


def main():
    print("=" * 60)
    print("EMBODIMENT 2: Cross-Protocol Meta-Learning Adaptation")
    print("Wi-Fi + BLE → NR (10-shot, same trajectory)")
    print("=" * 60)

    result = simulate_meta_learning_demo(seed=42)

    print("\n--- Source Domain (Chengdu) ---")
    print("  Wi-Fi tokens:  %d" % result["n_source_tokens"]["wifi"])
    print("  BLE tokens:    %d" % result["n_source_tokens"]["ble"])

    print("\n--- Target Domain (same trajectory) ---")
    print("  4G/5G NR tokens: %d" % result["n_target_tokens"])
    print("  Adaptation shots: %d" % result["n_adaptation_shots"])

    print("\n--- Adaptation Results ---")
    print("  Random projection loss:  %.6f" % result["random_projection_loss"])
    print("  Before adaptation:       %.6f" % result["unadapted_query_loss"])
    print("  Adapted loss (10-shot):  %.6f" % result["adapted_loss"])
    print("  Improvement factor:      %.1fx" % result["improvement_factor"])

    print("\n--- Meta-Training Convergence ---")
    if result["meta_train_losses"]:
        print("  Initial loss: %.6f" % result["meta_train_losses"][0])
        print("  Final loss:   %.6f" % result["meta_train_losses"][-1])
        reduction = (
            1 - result["meta_train_losses"][-1] / result["meta_train_losses"][0]
        ) * 100
        print("  Reduction:    %.1f%%" % reduction)


if __name__ == "__main__":
    main()
