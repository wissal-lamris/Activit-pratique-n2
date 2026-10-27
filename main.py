import torch
import torchvision


def main():
    print("Activité pratique N°2 — Modèles génératifs avec PyTorch (MNIST)")
    print("PyTorch     :", torch.__version__)
    print("torchvision :", torchvision.__version__)
    print("CUDA disponible :", torch.cuda.is_available())
    print("Notebooks : 01_modele_discriminatif, 02_autoencodeur, 03_vae")


if __name__ == "__main__":
    main()
