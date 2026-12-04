"""
dataset.py : charge la base d'images et prepare les DataLoaders.

Idee generale :
    dossier/
        hortensia/  img1.png img2.png ...
        lys/        ...
        orchidee/   ...
        rose/       ...
        tulipe/     ...
    -> ImageFolder lit chaque sous-dossier comme une classe (0, 1, 2, 3, 4)
    -> on coupe la base en 70 % train / 15 % validation / 15 % test (seed fixe)
    -> les DataLoaders donnent des lots (batches) de tenseurs au reseau
"""

import os

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

# Moyenne et ecart-type d'ImageNet (valeurs standard, utilisees partout)
MOYENNE = [0.485, 0.456, 0.406]
ECART_TYPE = [0.229, 0.224, 0.225]


NIVEAUX_AUGMENTATION = ["aucune", "flip", "crop_flip", "complete"]


def creer_transformations(taille, augmentation):
    """Renvoie (transformation_train, transformation_valid).

    augmentation : "aucune", "flip", "crop_flip" ou "complete"
                   (True = "complete", False = "aucune", pour rester compatible)
    """
    if augmentation is True:
        augmentation = "complete"
    if augmentation is False or augmentation is None:
        augmentation = "aucune"
    if augmentation not in NIVEAUX_AUGMENTATION:
        raise ValueError(f"augmentation inconnue : {augmentation}")

    # Validation : toujours la meme chose, pas de hasard
    transformation_valid = transforms.Compose([
        transforms.Resize(taille),        # le plus petit cote devient `taille`
        transforms.CenterCrop(taille),    # carre taille x taille au centre
        transforms.ToTensor(),            # image -> tenseur [3, taille, taille] entre 0 et 1
        transforms.Normalize(MOYENNE, ECART_TYPE),
    ])

    if augmentation == "aucune":
        return transformation_valid, transformation_valid

    # Phase 6 du cours : on ajoute les transformations petit a petit
    if augmentation == "flip":
        transformation_train = transforms.Compose([
            transforms.Resize(taille),
            transforms.CenterCrop(taille),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(MOYENNE, ECART_TYPE),
        ])
        return transformation_train, transformation_valid

    if augmentation == "crop_flip":
        transformation_train = transforms.Compose([
            transforms.Resize(taille),
            transforms.CenterCrop(taille),
            transforms.RandomCrop(taille, padding=taille // 8),  # decalage aleatoire
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(MOYENNE, ECART_TYPE),
        ])
        return transformation_train, transformation_valid

    # "complete" : chaque epoch, l'image est un peu differente
    transformation_train = transforms.Compose([
        transforms.RandomResizedCrop(taille, scale=(0.7, 1.0)),  # zoom/decoupe aleatoire
        transforms.RandomHorizontalFlip(),                       # miroir gauche-droite
        transforms.RandomRotation(15),                           # petite rotation
        transforms.ColorJitter(brightness=0.2, contrast=0.2),    # lumiere / contraste
        transforms.ToTensor(),
        transforms.Normalize(MOYENNE, ECART_TYPE),
    ])
    return transformation_train, transformation_valid


def creer_dataloaders(dossier="processed_data", taille=128, augmentation="aucune",
                      taille_lot=64, part_valid=0.15, part_test=0.15, graine=42, nb_workers=None):
    """Renvoie (loader_train, loader_valid, loader_test, noms_classes).

    Decoupage par defaut : 70 % train / 15 % valid / 15 % test.
      - train : le reseau apprend dessus
      - valid : on regarde pendant l'entrainement pour choisir le meilleur modele
      - test  : on ne le regarde QU'UNE FOIS, a la fin, pour le score final
    """

    transformation_train, transformation_valid = creer_transformations(taille, augmentation)

    # Processus qui chargent les images en parallele (Colab n'a que 2 coeurs)
    if nb_workers is None:
        nb_workers = min(4, os.cpu_count() or 1)

    # Deux ImageFolder sur le MEME dossier, mais avec des transformations differentes.
    # (ImageFolder convertit toujours en RGB : une image en gris devient 3 canaux identiques.)
    base_train = datasets.ImageFolder(dossier, transform=transformation_train)
    base_eval = datasets.ImageFolder(dossier, transform=transformation_valid)  # valid + test

    # Melange des indices avec une graine fixe :
    # meme decoupage a chaque lancement et sur les deux ordinateurs.
    generateur = torch.Generator().manual_seed(graine)
    indices = torch.randperm(len(base_train), generator=generateur).tolist()
    nb_valid = int(len(indices) * part_valid)
    nb_test = int(len(indices) * part_test)
    indices_valid = indices[:nb_valid]
    indices_test = indices[nb_valid:nb_valid + nb_test]
    indices_train = indices[nb_valid + nb_test:]

    sous_base_train = Subset(base_train, indices_train)
    sous_base_valid = Subset(base_eval, indices_valid)
    sous_base_test = Subset(base_eval, indices_test)

    options = dict(batch_size=taille_lot, num_workers=nb_workers,
                   persistent_workers=nb_workers > 0)
    loader_train = DataLoader(sous_base_train, shuffle=True, **options)
    loader_valid = DataLoader(sous_base_valid, shuffle=False, **options)
    loader_test = DataLoader(sous_base_test, shuffle=False, **options)

    return loader_train, loader_valid, loader_test, base_train.classes


# Petit test : python dataset.py
if __name__ == "__main__":
    loader_train, loader_valid, loader_test, classes = creer_dataloaders()
    print("Classes :", classes)
    print("Images train :", len(loader_train.dataset))
    print("Images valid :", len(loader_valid.dataset))
    print("Images test  :", len(loader_test.dataset))
    images, etiquettes = next(iter(loader_train))
    print("Forme d'un lot d'images :", tuple(images.shape))
    print("Etiquettes du lot :", etiquettes[:10].tolist())
