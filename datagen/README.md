# datagen: the simple-python-synth dataset

The scripts that made the Hugging Face dataset
[`aemack/simple-python-synth`](https://huggingface.co/datasets/aemack/simple-python-synth),
the Python data the SEAM code model and its weight-sparse baseline were
trained on. It is an open stand-in for the "especially simple and repetitive
idioms" part of the training data of Gao et al. 2025, *Weight-sparse
transformers have interpretable circuits* (arXiv 2511.13653, appendix A.6),
which was not released. `README_hf.md` is the dataset card on the Hub (sizes,
generators, filter, caveats).

To train on the dataset you do not need these scripts:
`seam/scripts/prepare_data_code.sh` downloads and tokenizes it.

## How it was made

1. **A pool of example files** (`build_pool.py`). Short, simple Python files
   from two public datasets: real files from
   [Avelina/python-edu-cleaned](https://huggingface.co/datasets/Avelina/python-edu-cleaned)
   (at most 600 tokens each, so several fit in one prompt) and single
   functions from
   [BertilBraun/TinyPython](https://huggingface.co/datasets/BertilBraun/TinyPython)
   (each function's task description added as its docstring), deduplicated.
   Every file must pass the simplicity filter below.
2. **Generation** (`worker.py`, one process per GPU, with vLLM). Each prompt
   is a few example files from the pool in the code model's repository
   format (`<|file_sep|>name.py` followed by the file), ending with a new
   file name; the model writes that file. Three prompt styles: 3-6 real
   files, 8-12 TinyPython functions, or a mix. Base (not instruction-tuned)
   models `Qwen/Qwen2.5-Coder-7B` and `Qwen/Qwen2.5-Coder-1.5B`, temperature
   1.0, top-p 0.95, at most 768 generated tokens. A sample is kept when it is
   complete, passes the filter, is not a copy of a pool file and has not been
   seen before.
3. **The simplicity filter** (`simplepy.py`, shared by steps 1 and 2): the
   code parses as Python 3, is 40-1,024 tokens long in the 2,048-token Python
   tokenizer of Gao et al. (`tinypython_2k`, downloaded from OpenAI's public
   storage), at most 100 lines of at most 120 characters, nests blocks at
   most 4 deep, imports only from a small set of standard-library modules,
   has no long data literals, little non-ASCII text, no heavy repetition and
   at least 3 statements.
4. **Upload** (`upload.py`). The workers' output is merged, deduplicated
   across workers on the code with comments and blank lines removed, split
   into train and validation (about 0.5% of samples, chosen by a hash of the
   code), and written as parquet files to the Hub dataset repository.

It took about 9 hours on 8 H200 GPUs (4 per generator model).

## Running it

    pip install vllm pyarrow tiktoken huggingface_hub
    python build_pool.py PYTHON_EDU_DIR TINYPYTHON_DIR pool.parquet
    CUDA_VISIBLE_DEVICES=0 python worker.py --gpu 0 --pool pool.parquet \
        --model Qwen/Qwen2.5-Coder-1.5B --out out/      # one per GPU
    python upload.py --src out/ --stage stage/ --repo OWNER/NAME   # needs HF_TOKEN

`PYTHON_EDU_DIR` and `TINYPYTHON_DIR` are local downloads of the two source
datasets (`huggingface-cli download --repo-type dataset ...`). Generation is
sampled, so a rerun produces a different dataset of the same kind, not the
published files.
