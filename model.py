"""
Inverting a CNN: Class Visualization, DeepDream and Style Transfer from Scratch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - load_squeezenet_params
import os
import tempfile
import time
import urllib.request
import numpy as np
from tinygrad import Tensor
from tinygrad.nn.state import torch_load

SQUEEZENET_URLS = {
    "1_1": "https://download.pytorch.org/models/squeezenet1_1-b8a52dc0.pth",
    "1_0": "https://download.pytorch.org/models/squeezenet1_0-b66bff10.pth",
}

# Module-level cache for loaded SqueezeNet parameters.
_PARAM_CACHE = {}


def fetch_file(url):
    """
    Download a file from the given URL and cache it in the system
    temporary directory.

    Existing files are returned immediately without accessing the network.
    Downloads are retried up to three times to handle transient failures.
    Atomic replacement prevents incomplete downloads from being treated
    as valid files.
    """
    # Construct the final local file path using the URL's filename.
    local_path = os.path.join(
        tempfile.gettempdir(),
        os.path.basename(url)
    )

    # Return immediately if the file has already been downloaded.
    if os.path.exists(local_path):
        return local_path

    # Attempt to download the file up to three times.
    last_error = None
    file_bytes = None

    for attempt in range(3):
        try:
            with urllib.request.urlopen(url) as response:
                file_bytes = response.read()

            # Download succeeded.
            break

        except Exception as error:
            last_error = error

            # Wait briefly before retrying, but do not sleep after
            # the final unsuccessful attempt.
            if attempt < 2:
                time.sleep(0.5)

    else:
        # Re-raise the last error if all three attempts fail.
        raise last_error

    # Create a temporary filename containing the current process ID.
    # Keeping it in the same directory allows atomic replacement.
    temp_path = f"{local_path}.{os.getpid()}.tmp"

    try:
        # Write the downloaded bytes to the temporary file.
        with open(temp_path, "wb") as file:
            file.write(file_bytes)

        # Atomically move the completed file into its final location.
        os.replace(temp_path, local_path)

    finally:
        # Clean up any leftover temporary file if writing or replacing fails.
        if os.path.exists(temp_path):
            os.remove(temp_path)

    return local_path


def load_squeezenet_params(version="1_1"):
    """
    Load pretrained SqueezeNet ImageNet parameters and convert them
    into realized float32 CPU tensors.

    Supported versions:
        - "1_1": SqueezeNet 1.1
        - "1_0": SqueezeNet 1.0

    The resulting parameter dictionary is cached so that repeated
    calls for the same version return the identical dictionary object.
    """
    # Validate the requested SqueezeNet version.
    if version not in SQUEEZENET_URLS:
        raise ValueError(
            f"Unsupported SqueezeNet version: {version}. "
            f"Supported versions are {list(SQUEEZENET_URLS.keys())}."
        )

    # Return the cached parameters if this version was loaded before.
    if version in _PARAM_CACHE:
        return _PARAM_CACHE[version]

    # Download the pretrained weights or reuse the existing local file.
    weights_path = fetch_file(SQUEEZENET_URLS[version])

    # Load the pretrained state dictionary using tinygrad's torch loader.
    state_dict = torch_load(weights_path)

    # Convert every parameter into a realized float32 CPU tensor.
    params = {
        key: Tensor(
            value.to("CPU").numpy().astype(np.float32)
        ).realize()
        for key, value in state_dict.items()
    }

    # Cache the completed parameter dictionary.
    _PARAM_CACHE[version] = params

    return params

# Step 2 - fire_module
def fire_module(x, params, i):
    """
    Implement a SqueezeNet Fire module.

    Args:
        x: Input NCHW tensor.
        params: Dictionary containing pretrained SqueezeNet parameters.
        i: Index of the Fire module in the network checkpoint.

    Returns:
        Tensor containing the concatenated expansion outputs.
    """

    # Construct the parameter key prefix for this Fire module.
    prefix = f"features.{i}."

    # 1. Squeeze operation:
    # Apply a 1x1 convolution to reduce the number of channels,
    # followed by ReLU activation.
    s = x.conv2d(
        params[prefix + "squeeze.weight"],
        params[prefix + "squeeze.bias"],
        stride=1
    ).relu()

    # 2. Expand 1x1 operation:
    # Apply a 1x1 convolution to expand the squeezed representation,
    # followed by ReLU activation.
    a = s.conv2d(
        params[prefix + "expand1x1.weight"],
        params[prefix + "expand1x1.bias"],
        stride=1
    ).relu()

    # 3. Expand 3x3 operation:
    # Apply a 3x3 convolution with padding=1 to preserve
    # the spatial height and width, followed by ReLU activation.
    b = s.conv2d(
        params[prefix + "expand3x3.weight"],
        params[prefix + "expand3x3.bias"],
        stride=1,
        padding=1
    ).relu()

    # Concatenate both expansion outputs along the channel dimension.
    # This produces the final output of the Fire module.
    return a.cat(b, dim=1)

# Step 3 - SqueezeNet
from tinygrad import Tensor


class SqueezeNet:
    # Execution order and checkpoint indices for each SqueezeNet version.
    LAYOUT = {
        "1_1": [
            "conv1",
            "pool",
            ("fire2", 3),
            ("fire3", 4),
            "pool",
            ("fire4", 6),
            ("fire5", 7),
            "pool",
            ("fire6", 9),
            ("fire7", 10),
            ("fire8", 11),
            ("fire9", 12),
            "conv10",
        ],
        "1_0": [
            "conv1",
            "pool",
            ("fire2", 3),
            ("fire3", 4),
            ("fire4", 5),
            "pool",
            ("fire5", 7),
            ("fire6", 8),
            ("fire7", 9),
            ("fire8", 10),
            "pool",
            ("fire9", 12),
            "conv10",
        ],
    }

    def __init__(self, version="1_1"):
        """
        Initialize SqueezeNet with pretrained ImageNet parameters.

        Args:
            version: SqueezeNet version, either "1_1" or "1_0".
        """
        self.version = version
        self.params = load_squeezenet_params(version)

    def activations(self, x, upto=None):
        """
        Run the SqueezeNet forward pass and collect named activations.

        Args:
            x: Input image tensor in NCHW format.
            upto: Optional layer name at which to stop execution.

        Returns:
            Dictionary mapping layer names to their activation tensors.
        """
        activations = {}

        # Execute each operation in the selected network layout.
        for layer in self.LAYOUT[self.version]:

            # Initial convolution: features.0
            # A 3x3 convolution with stride 2 and no padding, followed by ReLU.
            if layer == "conv1":
                x = x.conv2d(
                    self.params["features.0.weight"],
                    self.params["features.0.bias"],
                    stride=2
                ).relu()

                activations["conv1"] = x

                # Stop immediately if conv1 is the requested layer.
                if upto == "conv1":
                    break

            # Max pooling operations do not have named activations.
            elif layer == "pool":
                x = x.max_pool2d(
                    3,
                    2,
                    ceil_mode=True
                )

            # Fire modules use their checkpoint indices to retrieve weights.
            elif isinstance(layer, tuple):
                name, index = layer

                # Execute the Fire module using the previously implemented function.
                x = fire_module(x, self.params, index)

                # Store the resulting activation under its layer name.
                activations[name] = x

                # Stop after computing the requested Fire module.
                if upto == name:
                    break

            # Final classification convolution: classifier.1
            elif layer == "conv10":
                # Apply a 1x1 convolution followed by ReLU.
                x = x.conv2d(
                    self.params["classifier.1.weight"],
                    self.params["classifier.1.bias"],
                    stride=1
                ).relu()

                activations["conv10"] = x

                # Stop after computing the final convolution if requested.
                if upto == "conv10":
                    break

        return activations

    def __call__(self, x):
        """
        Compute ImageNet classification logits.

        Args:
            x: Input image tensor in NCHW format.

        Returns:
            Logits tensor of shape (batch_size, 1000).
        """
        # Run the complete forward pass and retrieve the final activation.
        conv10 = self.activations(x)["conv10"]

        # Average across spatial dimensions to obtain one score per class.
        return conv10.mean(axis=(2, 3))

# Step 18 - activation_maximization
import numpy as np
from tinygrad import Tensor

def activation_maximization(
    net,
    layer,
    channel,
    size=128,
    steps=80,
    lr=0.05,
    lam_tv=0.02,
    jitter=4,
    seed=0
):
    """
    Generate an optimal stimulus for one channel of a CNN layer.

    Args:
        net: SqueezeNet model.
        layer: Target layer name.
        channel: Channel index to maximize.
        size: Image height and width.
        steps: Number of gradient ascent iterations.
        lr: Gradient ascent learning rate.
        lam_tv: Total variation regularization strength.
        jitter: Maximum random spatial shift.
        seed: Random seed for reproducibility.

    Returns:
        Optimized image, initial activation and final activation.
    """

    # Generate the initial image using the specified seed.
    x0 = np.random.default_rng(seed).normal(
        0.0,
        0.1,
        (1, 3, size, size)
    ).astype(np.float32)

    # Define the objective as the mean activation of the selected channel.
    def objective(t):
        return net.activations(
            t,
            upto=layer
        )[layer][:, channel].mean()

    # Create exactly one gradient function for this objective.
    grad_fn = make_grad_fn(objective)

    # Measure the objective at the initial image.
    start, _ = grad_fn(x0)

    # Optimize the image using the existing regularized ascent routine.
    # Keep the default weight decay and explicitly disable Gaussian blur.
    x = regularized_ascent(
        grad_fn,
        x0,
        steps=steps,
        lr=lr,
        lam_tv=lam_tv,
        jitter=jitter,
        blur_every=0,
        seed=seed
    )

    # Measure the objective again after optimization.
    end, _ = grad_fn(x)

    # Return the image as float32 and both measurements as Python floats.
    return (
        x.astype(np.float32, copy=False),
        float(start),
        float(end)
    )


def live_channels(net, layer, size=128, seed=0):
    """
    Return active channels sorted by decreasing mean activation.

    Only channels with a strictly positive mean activation are retained.
    """

    # Generate the same seeded initial noise image.
    x0 = np.random.default_rng(seed).normal(
        0.0,
        0.1,
        (1, 3, size, size)
    ).astype(np.float32)

    # Compute the selected layer's activation at the initial image.
    activation = net.activations(
        Tensor(x0),
        upto=layer
    )[layer].numpy()

    # Calculate the mean activation of each channel.
    means = activation.mean(axis=(0, 2, 3))

    # Sort channel indices by decreasing mean activation.
    order = np.argsort(means)[::-1]

    # Keep only positively activated channels and return Python integers.
    channels = [
        int(i)
        for i in order
        if means[i] > 0.0
    ]

    return channels

