import gradio as gr
import torch

def check_gpu():
    return {
        "GPU Available": torch.cuda.is_available(),
        "GPU Name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "No local NVIDIA GPU",
        "Execution": "Local desktop"
    }

app = gr.Interface(
    fn=check_gpu,
    inputs=[],
    outputs="json",
    title="GPU Access Test"
)

app.launch()
