"""
train_transfer.py : Transfer Learning avec MobileNetV2 (Etape 4 du projet).

MobileNetV2 a deja ete entraine sur ImageNet (1,2 million de photos, 1000 classes).
On reutilise ce qu'il sait deja voir (bords, textures, formes) pour nos 5 fleurs.

Deux techniques demandees par l'enonce :
  - feature_extraction : on GELE toutes les couches Conv (features) et on remplace
                         uniquement la derniere couche (classifieur) -> seule elle apprend
  - fine_tuning        : on DEGELE tout le reseau et on reentraine tous les etages,
                         avec un LR 10 fois plus petit pour ne pas detruire ce qu'il sait

Exemples :
    python train_transfer.py --mode feature_extraction
    python train_transfer.py --mode feature_extraction --aug complete
    python train_transfer.py --mode fine_tuning --depart resultats/mnv2_fe/meilleur_modele.pth
"""

import argparse
import os

import torch
import torch.nn as nn
from torchvision import models

from dataset import NIVEAUX_AUGMENTATION, creer_dataloaders
from entrainement import entrainer


def creer_mobilenet(nb_classes):
    """MobileNetV2 pre-entraine sur ImageNet, avec une nouvelle derniere couche."""
    modele = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
    # Ancienne derniere couche : Linear(1280 -> 1000 classes ImageNet)
    # Nouvelle derniere couche : Linear(1280 -> 5 fleurs), poids aleatoires
    modele.classifier[1] = nn.Linear(modele.classifier[1].in_features, nb_classes)
    return modele


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["feature_extraction", "fine_tuning"], required=True)
    parser.add_argument("--dossier", default="processed_data")
    parser.add_argument("--taille", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=None,
                        help="par defaut : 1e-3 (feature extraction), 1e-4 (fine tuning)")
    parser.add_argument("--aug", choices=NIVEAUX_AUGMENTATION, default="aucune")
    parser.add_argument("--depart", default=None,
                        help="fine tuning : partir des poids d'une feature extraction deja faite")
    parser.add_argument("--scheduler", action="store_true")
    parser.add_argument("--nom", default=None)
    parser.add_argument("--racine", default="resultats")
    parser.add_argument("--graine", type=int, default=None,
                        help="graine du hasard pour les repetitions (le decoupage ne change pas)")
    args = parser.parse_args()

    if args.graine is not None:
        torch.manual_seed(args.graine)

    if args.lr is None:
        args.lr = 1e-3 if args.mode == "feature_extraction" else 1e-4

    nom = args.nom or f"mnv2_{args.mode}_aug-{args.aug}"
    dossier_resultats = os.path.join(args.racine, nom)
    appareil = "cuda" if torch.cuda.is_available() else "cpu"
    print("Experience :", nom)
    print("Appareil :", appareil)

    loader_train, loader_valid, loader_test, classes = creer_dataloaders(
        dossier=args.dossier, taille=args.taille, augmentation=args.aug)

    modele = creer_mobilenet(len(classes))
    if args.depart:
        # Methode en 2 temps (Chollet) : d'abord feature extraction, puis fine tuning
        modele.load_state_dict(torch.load(args.depart, map_location="cpu"))
        print("Poids de depart :", args.depart)
    modele = modele.to(appareil)

    partie_gelee = None
    if args.mode == "feature_extraction":
        for parametre in modele.features.parameters():
            parametre.requires_grad = False       # les couches Conv n'apprennent plus
        partie_gelee = modele.features            # et leurs BatchNorm restent en mode eval
        parametres_a_entrainer = modele.classifier.parameters()
    else:
        for parametre in modele.parameters():
            parametre.requires_grad = True        # tout le reseau apprend
        parametres_a_entrainer = modele.parameters()

    nb_total = sum(p.numel() for p in modele.parameters())
    nb_entraines = sum(p.numel() for p in modele.parameters() if p.requires_grad)
    print(f"Parametres : {nb_total:,} au total, {nb_entraines:,} entraines")

    optimiseur = torch.optim.Adam(parametres_a_entrainer, lr=args.lr)
    scheduler = None
    if args.scheduler:
        jalons = [args.epochs // 2, args.epochs * 3 // 4]
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optimiseur, milestones=jalons, gamma=0.1)

    config = dict(nom=nom, modele="MobileNetV2", mode=args.mode, optimiseur="adam", lr=args.lr,
                  aug=args.aug, scheduler=args.scheduler, depart=args.depart, taille=args.taille,
                  epochs=args.epochs, nb_parametres=nb_total, nb_parametres_entraines=nb_entraines,
                  graine=args.graine)
    entrainer(modele, (loader_train, loader_valid, loader_test), classes, optimiseur,
              args.epochs, dossier_resultats, config, scheduler=scheduler, partie_gelee=partie_gelee)


if __name__ == "__main__":
    main()
