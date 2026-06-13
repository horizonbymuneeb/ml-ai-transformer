import torch
from transformers import AutoModelForSeq2SeqLM
import logging

logging.basicConfig(level=logging.INFO)

class Model:
    def __init__(self) -> None:
        self.model = AutoModelForSeq2SeqLM.from_pretrained("facebook/bart-base")

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model(input_ids)
