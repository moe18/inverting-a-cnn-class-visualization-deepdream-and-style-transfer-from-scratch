# Inverting a CNN: Class Visualization, DeepDream and Style Transfer from Scratch

Can an image classifier generate images? Murphy's Probabilistic Machine Learning says yes, with the help of a prior, and this project tests that on real ImageNet weights, in tinygrad and without any imaging library. You download SqueezeNet 1.1 and 1.0, write the forward pass by hand, and add a small PNG writer so that the images you generate appear in the output panel of each step. Then you climb log p(y = c | x) in pixel space. Under a Gaussian prior, goose and ostrich reach a target probability of 0.998 and the image is a flat grey rectangle: its high-frequency share of 0.79 matches white noise (0.80), and SqueezeNet 1.0, which had no part in making it, ranks the target between 355th and 528th of 1,000 classes over five seeds. Add a TV prior, jitter and blur, and you get recognizable birds (the same five seeds: high-frequency share 0.12, and the second network ranks the target first every time, with probability 0.54 to 0.98). An ablation over eight classes shows which part matters, and a real MALA chain shows why exact sampling cannot do this: it accepts 99 percent of its proposals and stays at white noise. You then generate optimal stimuli from conv1 to conv10 (14.6.3), retrieve the real images that excite them, write DeepDream with octaves (14.6.4), and build Gram-matrix style transfer with both Adam and L-BFGS. AdaIN and a small trained decoder finish the study (14.6.5.2). Several of the book's statements do not survive contact with the numbers, and you check each one: the Sobel-energy prior is not the TV prior, since a checkerboard has zero Sobel energy; an unweighted sum over style layers puts 90 percent of the loss in fire5; on this setup L-BFGS reaches lower energy than Adam for the same number of gradients (231 against 255 after 150), although the book recommends Adam; and DeepDream's dog parts are real on the raccoon (dog probability 0.008 to between 0.74 and 1.00) but absent from an airplane or a noise image. Starting from the content image, as the book advises, matters more than the optimizer, though the energy hides it: 231 against 235, with a correlation to the raccoon of 0.81 against 0.09. What differs from the book's figures: SqueezeNet rather than AlexNet or Inception, 224-pixel images, procedurally painted style images, and a toy decoder that keeps only a rough outline of the content. The assembled script runs the whole study in five to nine minutes on the CPU image.

## How to run

```bash
python scaffold.py
```

## Steps

- [x] **1.** load_squeezenet_params
- [x] **2.** fire_module
- [x] **3.** SqueezeNet
- [x] **18.** activation_maximization

---

Built on Deep-ML.
