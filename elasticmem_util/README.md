# Model download
- We use the model from [PowerInfer](https://github.com/Tiiny-AI/PowerInfer)

| Base Model            | PowerInfer GGUF                                                                                               |
| --------------------- | ------------------------------------------------------------------------------------------------------------- |
| LLaMA(ReLU)-2-7B      | [PowerInfer/ReluLLaMA-7B-PowerInfer-GGUF](https://huggingface.co/PowerInfer/ReluLLaMA-7B-PowerInfer-GGUF)     |
| LLaMA(ReLU)-2-13B     | [PowerInfer/ReluLLaMA-13B-PowerInfer-GGUF](https://huggingface.co/PowerInfer/ReluLLaMA-13B-PowerInfer-GGUF)   |
| ProSparse-LLaMA-2-7B  | [PowerInfer/ProSparse-LLaMA-2-7B-GGUF](https://huggingface.co/PowerInfer/prosparse-llama-2-7b-gguf)           |
| ProSparse-LLaMA-2-13B | [PowerInfer/ProSparse-LLaMA-2-13B-GGUF](https://huggingface.co/PowerInfer/prosparse-llama-2-13b-gguf)         |                 |
| Bamboo-DPO-7B 🌟       | [PowerInfer/Bamboo-DPO-v0.1-gguf](https://huggingface.co/PowerInfer/Bamboo-DPO-v0.1-gguf)                     |

# Our Environment 
- Python: 3.11.8
- Torch: 2.4.0
- Numpy: 1.26.4
# Generate our required model
## Command

`python generate_new_model.py --source_file /data/ReluLLaMa/llama-7b-relu.powerinfer.gguf --dest_file /data/ReluLLaMa/llama-7b-relu_permute.powerinfer.gguf --activation_path /data/zzx/ReluLLaMa/activation --output_file /data/zzx/ReluLLaMa/llama-7b-relu_permute.powerinfer.gguf.freq.gpuidx --layer_count 32`
`

## Meaning

- You can find the actual meaning by runing `python generate_new_model.py --help`

## Notice

- the activation frequence folder is included in the above download link


# Check the generated gguf file
- use our parse_gguf.py: `python parse_gguf.py --file /data/xx.gguf`