"""
train_cnn.py : entraine un petit CNN (TinyCNN) "from scratch" sur nos 5 fleurs.

On suit la progression de la fiche "Session 1 : From scratch" du cours :
une seule option change a chaque experience.

Exemples :
    python train_cnn.py                                   # base : Adam 1e-3, sans augmentation
    python train_cnn.py --lr 1e-2 --epochs 20             # Phase 1-2 : autre LR
    python train_cnn.py --optimiseur sgd                  # Phase 3 : SGD
    python train_cnn.py --sans_batchnorm                  # Phase 4 : sans BatchNorm
    python train_cnn.py --scheduler --epochs 50           # Phase 5 : scheduler
    python train_cnn.py --aug flip                        # Phase 6 : aucune / flip / crop_flip / complete
    python train_cnn.py --bloc double                     # Phase 7 : Better CNN
    python train_cnn.py --taille 64                       # resolution 64x64

Resultats dans <racine>/<nom>/ : courbes.png, historique.csv, matrice_confusion.csv,
                                 meilleur_modele.pth, resume.json
"""

import argparse
import os

import torch
import torch.nn as nn

from dataset import NIVEAUX_AUGMENTATION, creer_dataloaders
from entrainement import entrainer


# ---------------------------------------------------------------- Le reseau
def bloc_conv(entree, sortie, batchnorm=True, double=False):
    """Divise la taille de l'image par 2.
    simple : Conv -> (BatchNorm) -> ReLU -> MaxPool
    double : (Conv -> BatchNorm -> ReLU) x 2 -> MaxPool   (Phase 7 du cours)
    """
    couches = []
    nb_conv = 2 if double else 1
    for i in range(nb_conv):
        couches.append(nn.Conv2d(entree if i == 0 else sortie, sortie, kernel_size=3, padding=1))
        if batchnorm:
            couches.append(nn.BatchNorm2d(sortie))
        couches.append(nn.ReLU())
    couches.append(nn.MaxPool2d(2))
    return nn.Sequential(*couches)


class TinyCNN(nn.Module):
    def __init__(self, nb_classes, batchnorm=True, double=False):
        super().__init__()
        # Partie "features" : 128x128 -> 64 -> 32 -> 16 -> 8 -> 4
        canaux = [3, 32, 64, 128, 256, 256]
        self.features = nn.Sequential(*[
            bloc_conv(canaux[i], canaux[i + 1], batchnorm, double) for i in range(5)
        ])
        # GAP : moyenne de chaque carte -> un vecteur de 256 valeurs
        self.gap = nn.AdaptiveAvgPool2d(1)
        # Partie "classifieur"
        self.classifieur = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(256, nb_classes),   # sortie : 5 scores (logits), un par fleur
        )

    def forward(self, x):
        x = self.features(x)
        x = self.gap(x)
        return self.classifieur(x)


# ---------------------------------------------------------------- Programme
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dossier", default="processed_data")
    parser.add_argument("--taille", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--optimiseur", choices=["adam", "sgd"], default="adam")
    parser.add_argument("--lr", type=float, default=None,
                        help="par defaut : 1e-3 pour Adam, 1e-2 pour SGD (valeurs du cours)")
    parser.add_argument("--sans_batchnorm", action="store_true")
    parser.add_argument("--bloc", choices=["simple", "double"], default="simple")
    parser.add_argument("--aug", choices=NIVEAUX_AUGMENTATION, default="aucune")
    parser.add_argument("--augmentation", action="store_true", help="raccourci pour --aug complete")
    parser.add_argument("--scheduler", action="store_true",
                        help="divise le LR par 10 a 50 %% puis a 75 %% des epochs")
    parser.add_argument("--nom", default=None, help="nom du dossier de resultats")
    parser.add_argument("--racine", default="resultats", help="dossier qui contient les resultats")
    parser.add_argument("--graine", type=int, default=None,
                        help="graine du hasard (poids initiaux, ordre des lots) pour les repetitions")
    args = parser.parse_args()

    # Le decoupage train/valid/test ne change PAS (graine 42 dans dataset.py) :
    # seule l'aleatoire de l'entrainement change d'une repetition a l'autre.
    if args.graine is not None:
        torch.manual_seed(args.graine)

    if args.augmentation:
        args.aug = "complete"
    if args.lr is None:
        args.lr = 1e-3 if args.optimiseur == "adam" else 1e-2

    nom = args.nom or f"cnn_{args.optimiseur}_lr{args.lr:g}_aug-{args.aug}" + \
        ("_scheduler" if args.scheduler else "") + ("_sansBN" if args.sans_batchnorm else "") + \
        ("_double" if args.bloc == "double" else "") + f"_{args.taille}px"
    dossier_resultats = os.path.join(args.racine, nom)

    appareil = "cuda" if torch.cuda.is_available() else "cpu"
    print("Experience :", nom)
    print("Appareil :", appareil)

    loader_train, loader_valid, loader_test, classes = creer_dataloaders(
        dossier=args.dossier, taille=args.taille, augmentation=args.aug)
    print("Classes :", classes)
    print(f"Train : {len(loader_train.dataset)} | Valid : {len(loader_valid.dataset)} | "
          f"Test : {len(loader_test.dataset)} images")

    modele = TinyCNN(len(classes), batchnorm=not args.sans_batchnorm,
                     double=args.bloc == "double").to(appareil)
    nb_parametres = sum(p.numel() for p in modele.parameters())
    print(f"Parametres du modele : {nb_parametres:,}")

    if args.optimiseur == "adam":
        optimiseur = torch.optim.Adam(modele.parameters(), lr=args.lr)
    else:
        # Valeurs recommandees par le cours pour SGD
        optimiseur = torch.optim.SGD(modele.parameters(), lr=args.lr,
                                     momentum=0.9, weight_decay=1e-4)

    # Scheduler (Phase 5 du cours) : grand LR au debut pour avancer vite,
    # puis plus petit pour se stabiliser. Ex. 50 epochs : LR / 10 a l'epoch 25, puis a 37.
    scheduler = None
    if args.scheduler:
        jalons = [args.epochs // 2, args.epochs * 3 // 4]
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optimiseur, milestones=jalons, gamma=0.1)
        print("Scheduler : LR divise par 10 aux epochs", jalons)

    config = dict(nom=nom, modele="TinyCNN", optimiseur=args.optimiseur, lr=args.lr,
                  aug=args.aug, scheduler=args.scheduler, batchnorm=not args.sans_batchnorm,
                  bloc=args.bloc, taille=args.taille, epochs=args.epochs,
                  nb_parametres=nb_parametres, graine=args.graine)
    entrainer(modele, (loader_train, loader_valid, loader_test), classes, optimiseur,
              args.epochs, dossier_resultats, config, scheduler=scheduler)


# Obligatoire sous Windows quand le DataLoader utilise plusieurs workers
if __name__ == "__main__":
    main()
