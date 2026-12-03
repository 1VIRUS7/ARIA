
import sys
import torch

from transformers import (
    Qwen2_5_VLForConditionalGeneration,
    AutoProcessor,
)
from qwen_vl_utils import process_vision_info

MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"

def main():
    if len(sys.argv) < 2:
        print("Usage: python test_vision.py <image_path>")
        return

    image_path = sys.argv[1]

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available!")

    print("=" * 50)
    print("GPU:", torch.cuda.get_device_name(0))
    print("Torch:", torch.__version__)
    print("Loading processor...")

    min_pixels = 256 * 28 * 28
    max_pixels = 512 * 28 * 28

    processor = AutoProcessor.from_pretrained(
        MODEL_ID,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
    )

    print("Loading model...")

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float16,
        device_map="auto",
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
    )

    model.eval()

    print("Model loaded successfully!")
    print("Model device:", next(model.parameters()).device)

    if hasattr(model, "hf_device_map"):
        print("Device map:", model.hf_device_map)
    else:
        print("Device map: Not exposed by this model instance")

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "image": image_path,
                },
                {
                    "type": "text",
                    "text": "Describe this image in detail.",
                },
            ],
        }
    ]

    print("Processing image...")

    text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    image_inputs, video_inputs = process_vision_info(messages)

    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    )

    inputs = inputs.to("cuda")

    print("Running inference...")

    with torch.inference_mode():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=128,
            do_sample=False,
        )

    generated_ids_trimmed = [
        output_ids[len(input_ids):]
        for input_ids, output_ids in zip(
            inputs.input_ids,
            generated_ids,
        )
    ]

    output = processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )

    print("\n" + "=" * 50)
    print("MODEL RESPONSE:")
    print(output[0])
    print("=" * 50)

    allocated = torch.cuda.memory_allocated(0) / 1024**3
    reserved = torch.cuda.memory_reserved(0) / 1024**3
    peak = torch.cuda.max_memory_allocated(0) / 1024**3

    print(f"GPU allocated: {allocated:.2f} GB")
    print(f"GPU reserved:  {reserved:.2f} GB")
    print(f"Peak GPU memory: {peak:.2f} GB")

    print("\nVision test completed!")

if __name__ == "__main__":
    main()
