# Hardware and computing requirements

## What was used

| | Experiment 001 | Experiment 002 |
|---|---|---|
| Processor | 2-core CPU | NVIDIA RTX 3060, 12 GB (one GPU) |
| System | Linux | Windows |
| Python | 3.12 or later | 3.12 |
| PyTorch | 2.16 | 2.14.1 (CUDA 12.6 build) |
| Transformers | 5.27 | 5.27.1 |
| Precision | bfloat16 | bfloat16 base model |

## What you need for experiment 002

- A CUDA GPU with 12 GB. Peak use by the process was 9.0 GiB, while training the outside observer. Training the report peaked at 6.7 GiB.
- About 5 GB of disk for the models, and about 250 MB for saved activations and adapters.
- Time on an RTX 3060: the run has a 120-minute limit and used all of it before the last evaluation.

On Windows, a process that exceeds the card's memory can spill into system memory and slow down without any error. The code caps its own memory to prevent this.

## Tests

The tests run on a CPU with tiny random models. They download no weights.
