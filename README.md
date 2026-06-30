This is the implementation of paper: "Breaking Memory Wall for Fast Edge LLM Inference Using Contextual Sparsity"
# Our Environment
- CUDA version: cuda-12.2
- CMake version: 3.28.3
- GPU: RTX 4090 or RTX 4070 Super
# Model Preparation
- See the `README.md` in elasticmem_util folder
# Build
-  for debug: `cmake -S . -B build -DLLAMA_CUBLAS=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_BUILD_TYPE=Debug`
-  for release:  `cmake -S . -B build -DLLAMA_CUBLAS=ON -DCMAKE_CUDA_ARCHITECTURES=89`
# Run
## Single request running
Command
-  `./build/bin/main -m /data/model.gguf --seed 42 -n 100  -t 8 -p "Once upon a time" --no-mmap --temp 0`

Meaning
- If you want to inference with only one prompt, use the above command (for most of local deployment scenarios)
- `-t 24`: use 8 CPU threads num to finish CPU computation (especially matrix multiplication)
- `-n 100`: means generate 100 tokens
- `-p xx`: xx is the prompt
- `--no-mmap`: disable the model file mmap
- `--temp 0`" set the temperature to 0

Notice
- You can set appropriate thread num to improve the performance (No constant value)

## Batch Running
Command
- `./build_release/bin/batched /data/model.gguf "Once upon a time" 16 100 24`

Meaning
- `16`: the number of requests is 16
- `100`: means generate 100 tokens at most
- `24`: the number CPU threads

Notice
- You can set appropriate thread num to improve the performance (No constant value)