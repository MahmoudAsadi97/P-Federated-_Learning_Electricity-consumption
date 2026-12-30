# One image for the server, the clients and the runner: the official Flower image plus PyTorch.
# The app itself is not in the image: Flower sends it to the clients when a run starts.
FROM flwr/supernode:1.47.0-py3.12-ubuntu24.04

# The CPU build keeps the image small (about 2.3 GB). The normal build from PyPI brings NVIDIA files: 12.5 GB.
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
RUN python -m pip install --no-cache-dir torch==2.9.1 --index-url ${TORCH_INDEX}
