import torch
from src.model import Model

def main():
    mod = Model()
    dummy = torch.tensor([[0, 1, 2]])
    out = mod.forward(dummy)
    print("Model output shape:", out.shape)

if __name__ == "__main__":
    main()
