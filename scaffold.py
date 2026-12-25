"""
Inverting a CNN: Class Visualization, DeepDream and Style Transfer from Scratch scaffold.

Run this with: python scaffold.py
Uses functions defined in model.py.
"""

from model import *  # noqa: F401, F403 (pulls in your solution functions)

"""Inverting a CNN: Class Visualization, DeepDream and Style Transfer from Scratch.

Runs the whole study once with seed 0, on real ImageNet weights (SqueezeNet 1.1, judged by SqueezeNet 1.0).
"""
import os
import time


# Ranges measured over seeds 0-4 when the project was calibrated (this script runs seed 0).
RANGES = {
    "grey": "judge rank 355-528, judge p under 0.001, hf 0.79",
    "regularized": "judge rank 1 for all seeds, judge p 0.54-0.98, hf 0.07-0.15",
    "mala": "accept 0.97-1.00 at eps 0.001, 0.35-0.57 at eps 0.1; p(goose) near 1e-7; pixel std 1.00",
    "dream_mean": "P(dog) 0.74-1.00", "dream_l2": "P(dog) 0.02-0.78", "dream_octaves": "P(dog) 0.00-0.88",
    "style": "adam_content 255, adam_noise 263-265, lbfgs_content 231, lbfgs_noise 234-235 after 150; correlation 0.81, 0.02-0.03, 0.81, 0.08-0.10",
    "decoder": "content 14-20, style 1.7-2.8 (the raccoon: 3.71; optimization: content 30, style 0.014); 89-182 s of training, 0.15-0.23 s per image; optimization 7-13 s per image",
}


def main() -> None:
    t0 = time.time()
    rep = inverting_report(seed=0)
    print("the raccoon: top classes", [(c, round(p, 3)) for c, p in rep["raccoon"]["top"]], f"dog probability {rep['raccoon']['dog']:.3f}, high-frequency share {rep['raccoon']['hf']:.3f}")
    print("\n1. Class visualization (14.6.1-14.6.2): target p on SqueezeNet 1.1 | judge p and rank on SqueezeNet 1.0 | high-frequency share")
    for name, r in rep["classes"].items():
        for kind in ("grey", "regularized"):
            v = r[kind]
            print(f"   {name:8s} {kind:12s} p {v['p']:.3f} | judge {v['judge_p']:.4f}, rank {v['judge_rank']:4d} | hf {v['hf']:.3f}")
    print("   (white noise has hf 0.804; a photo about 0.03)")
    print("   over seeds 0-4, goose and ostrich:", "grey:", RANGES["grey"], "| regularized:", RANGES["regularized"])
    print("   over 8 classes and 2 seeds, judge median rank: Gaussian 374, gradient normalization alone 113, jitter alone 1.5, blur alone 2, TV alone 1, all three 1")
    print("\n2. Exact MALA under the N(0, I) prior, 96 x 96, 60 steps")
    for eps, m in rep["mala"].items():
        print(f"   eps {eps:<6} accept {m['accept']:.2f} | p(goose) {m['p']:.1e} | pixel std {m['std']:.2f}")
    print("   over seeds 0-4:", RANGES["mala"])
    print("\n3. What the neurons learned (14.6.3)")
    for layer, s in rep["stimuli"].items():
        r, j = rep["receptive"][layer]
        print(f"   {layer:7s} receptive field {r:3d} px | channel {s['channel']:4d} activation {s['start']:8.2f} -> {s['end']:8.2f}")
    print("   top-20 class purity on CIFAR-10, chance about 0.22: " + ", ".join(f"{k} {v:.3f}" for k, v in rep["purity"].items()))
    d = rep["dream"]
    print(f"\n4. DeepDream on the raccoon (14.6.4), P(any dog class) starts at {d['start_dog']:.3f}")
    print(f"   mean objective (the book's)    P(dog) {d['mean']['dog']:.3f} | feature correlation with the start {d['mean']['corr']:.3f} | hf of the change {d['mean']['hf_change']:.3f}")
    print(f"   squared objective (original)   P(dog) {d['l2']['dog']:.3f} | feature correlation with the start {d['l2']['corr']:.3f} | hf of the change {d['l2']['hf_change']:.3f}")
    print(f"   three octaves, mean objective  P(dog) {d['octaves']['dog']:.3f} | hf of the change {d['octaves']['hf_change']:.3f}")
    print("   over seeds 0-4:", RANGES["dream_mean"], "(mean) |", RANGES["dream_l2"], "(squared) |", RANGES["dream_octaves"], "(octaves)")
    print("   on other starts with the mean objective: ship 0.42-0.53, airplane 0.00, noise 0.00, and a cat falls from 0.42 to 0.00")
    s = rep["style"]
    print("\n5. Style transfer (14.6.5.1), raccoon + swirl at 192 x 192")
    print("   share of the unweighted style loss by layer: " + ", ".join(f"{k} {v:.4f}" for k, v in s["shares"].items()))
    print("   lowest energy after 10, 40, 150 gradient evaluations | correlation of the result with the raccoon's grey levels")
    for name, r in s["runs"].items():
        print(f"   {name:14s} {r['energy10']:8.1f} {r['energy40']:8.1f} {r['energy150']:8.1f} | {r['pixel_corr']:.3f}")
    print("   over seeds 0-4:", RANGES["style"])
    t = rep["decoder"]
    print(f"\n6. Amortized AdaIN decoder (14.6.5.2), 96 x 96: loss {t['first_loss']:.0f} -> {t['last_loss']:.1f} in {t['train_seconds']:.0f} s of training")
    print(f"   the raccoon itself:              content {t['content_image']['content']:.2f}, style {t['content_image']['style']:.4f}")
    print(f"   decoder:      {t['forward_seconds']:5.2f} s per image | content {t['decoder']['content']:.2f}, style {t['decoder']['style']:.4f}")
    print(f"   optimization: {t['opt_seconds']:5.1f} s per image | content {t['optimized']['content']:.2f}, style {t['optimized']['style']:.4f}")
    print("   over seeds 0-4:", RANGES["decoder"])
    try:
        os.makedirs("inverting_cnn_outputs", exist_ok=True)
        for name, img in rep["images"].items():
            with open(os.path.join("inverting_cnn_outputs", name + ".png"), "wb") as f:
                f.write(png_bytes(img))
        print("\nimages saved in inverting_cnn_outputs/")
    except OSError:
        pass
    print("seconds per block: " + ", ".join(f"{k} {v:.0f}" for k, v in rep["seconds"].items()))
    print(f"study finished in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()

