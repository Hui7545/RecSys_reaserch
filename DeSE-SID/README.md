# DeSE-SID Beauty single-GPU reproduction

This repository reproduces the DeSE-SID semantic-ID hierarchy and its TIGER next-item recommender on one Google Colab A100 GPU. The experiment uses Amazon Reviews 2014 Beauty 5-core, Sentence-T5-base product features, seed 42, and the GrIS leave-one-out sequence construction that uses each user's final item as the test target and the preceding history prefix as input. The DeSE-SID graph itself excludes the final two interactions per user when it builds training transitions.

## Colab A100 run

Open [DeSE-SID-Colab-A100.ipynb](DeSE-SID-Colab-A100.ipynb) in Colab, select an A100 GPU runtime, then run the cells in order. The first cell updates an existing /content checkout when available or clones the repository when needed. The notebook installs the Colab dependencies, verifies the preserved cache, generates the SID hierarchy on cuda:0, trains TIGER in one process, and copies the outputs to Drive.

The checked-in cache contains 12,101 ASINs, 22,363 user sequences, their processed metadata text, and 768-dimensional Sentence-T5 embeddings. The embedding model does not need to run again. The raw SNAP review and metadata archives are not included. To rebuild a missing cache, main.py can download those source files from Stanford SNAP and regenerate the same cache.

The default SID stage uses the saved experiment settings.

    python main.py --device cuda:0 --seed 42 --output-dir outputs/Beauty/colab-a100/sid

It runs 600 updates with widths [1224, 216, 36, 6], three semantic neighbors, and the balanced assignment and structural-entropy losses from the saved configuration. It exports Beauty.sem_ids, item indexes, hierarchy labels, SID statistics, and the training report.

The TIGER stage uses one CUDA device and a single Python process.

    python train_tiger.py --sid-dir outputs/Beauty/colab-a100/sid --output-dir outputs/Beauty/colab-a100/tiger/seed-42

The default settings preserve the existing Beauty run's seed, global batch sizes of 512 for training and 32 for evaluation, learning rate, weight decay, T5 dimensions, beam width, sequence split, 20% validation cohort, and early stopping. The best model is selected by validation NDCG@10. Options --max-epochs, --patience, --train-batch-size, --eval-batch-size, and --num-workers override the matching values.

For reruns with different seeds, use separate SID and output directories so each trial keeps its own assignments and checkpoint.

## Local setup

Use Python 3.10 or newer and install PyTorch with a build that matches the machine's CUDA runtime. Install the remaining dependencies with:

    pip install -r requirements.txt

The file does not replace the machine's PyTorch build. main.py also supports CPU for the small codebook unit tests and supports cached or locally supplied item vectors.

## Outputs

The notebook writes the SID artifacts to outputs/Beauty/colab-a100/sid/ and TIGER records to outputs/Beauty/colab-a100/tiger/seed-42/. TIGER records include the requested and effective configuration, validation users and curve, best checkpoint, test predictions, final metrics, and a result summary. Runtime logs, TensorBoard events, checkpoints, and prediction arrays are ignored by Git. The notebook saves the complete run folder to MyDrive/DeSE-SID/Beauty/colab-a100/.

## Tests

Run the DeSE-SID unit tests from this directory with:

    python -m unittest -v test_sid

The notebook and training scripts target one GPU. train_tiger.py rejects CPU execution and any runtime exposing multiple CUDA devices.

## Data and attribution

The Beauty 5-core dataset originates from the Amazon Reviews 2014 collection released by Stanford SNAP. Product features use the sentence-transformers/sentence-t5-base encoder. The TIGER and GenRec modules are retained from the Graph-Informed Semantic IDs project and their license is included at [third_party/GENREC-LICENSE](third_party/GENREC-LICENSE). The hierarchy implements the DeSE structural-entropy method with Beauty-specific SID assignments documented by its training configuration and output statistics.
