"""
train_cnn.py : entraine un petit CNN (TinyCNN) "from scratch" sur nos 5 fleurs.

Exemples :
    python train_cnn.py                         # sans Data Augmentation
    python train_cnn.py --augmentation          # avec Data Augmentation
    python train_cnn.py --augmentation --scheduler --epochs 50
    python train_cnn.py --epochs 50 --nom essai2

Resultats dans resultats/<nom>/ : courbes.png, historique.csv, meilleur_modele.pth,
                                  matrice_confusion.csv
"""

import argparse
import csv
import os
import time

import matplotlib
matplotlib.use("Agg")  # pour sauvegarder les graphiques sans fenetre
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from dataset import creer_dataloaders


# ---------------------------------------------------------------- Le reseau
def bloc_conv(entree, sortie):
    """Conv -> BatchNorm -> ReLU -> MaxPool : divise la taille de l'image par 2."""
    return nn.Sequential(
        nn.Conv2d(entree, sortie, kernel_size=3, padding=1),
        nn.BatchNorm2d(sortie),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )


class TinyCNN(nn.Module):
    def __init__(self, nb_classes):
        super().__init__()
        # Partie "features" : 128x128 -> 64 -> 32 -> 16 -> 8 -> 4
        self.features = nn.Sequential(
            bloc_conv(3, 32),
            bloc_conv(32, 64),
            bloc_conv(64, 128),
            bloc_conv(128, 256),
            bloc_conv(256, 256),
        )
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


# ---------------------------------------------------------------- Une epoch
def une_epoch(modele, loader, critere, appareil, optimiseur=None):
    """Si optimiseur est donne : entrainement. Sinon : validation."""
    entrainement = optimiseur is not None
    modele.train(entrainement)

    total_loss, nb_corrects, nb_images = 0.0, 0, 0
    with torch.set_grad_enabled(entrainement):
        for images, etiquettes in loader:
            images, etiquettes = images.to(appareil), etiquettes.to(appareil)

            logits = modele(images)
            loss = critere(logits, etiquettes)

            if entrainement:
                optimiseur.zero_grad()   # 1. remettre les gradients a zero
                loss.backward()          # 2. calculer les gradients
                optimiseur.step()        # 3. mettre a jour les poids

            n = images.size(0)
            total_loss += loss.item() * n
            nb_corrects += (logits.argmax(1) == etiquettes).sum().item()
            nb_images += n

    return total_loss / nb_images, nb_corrects / nb_images


# ---------------------------------------------------------------- Graphiques
def tracer_courbes(historique, chemin):
    epochs = [h["epoch"] for h in historique]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(epochs, [h["loss_train"] for h in historique], label="train")
    ax1.plot(epochs, [h["loss_valid"] for h in historique], label="valid")
    ax1.set_title("Loss"); ax1.set_xlabel("epoch"); ax1.legend()
    ax2.plot(epochs, [h["acc_train"] for h in historique], label="train")
    ax2.plot(epochs, [h["acc_valid"] for h in historique], label="valid")
    ax2.set_title("Accuracy"); ax2.set_xlabel("epoch"); ax2.legend()
    fig.tight_layout()
    fig.savefig(chemin)
    plt.close(fig)


# ---------------------------------------------------------------- Programme
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dossier", default="processed_data")
    parser.add_argument("--taille", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--augmentation", action="store_true")
    parser.add_argument("--scheduler", action="store_true",
                        help="divise le LR par 10 a 50 %% puis a 75 %% des epochs")
    parser.add_argument("--nom", default=None, help="nom du dossier de resultats")
    args = parser.parse_args()

    nom = args.nom or ("cnn_avec_aug" if args.augmentation else "cnn_sans_aug")
    if args.nom is None and args.scheduler:
        nom += "_scheduler"
    dossier_resultats = os.path.join("resultats", nom)
    os.makedirs(dossier_resultats, exist_ok=True)

    appareil = "cuda" if torch.cuda.is_available() else "cpu"
    print("Appareil :", appareil)

    loader_train, loader_valid, loader_test, classes = creer_dataloaders(
        dossier=args.dossier, taille=args.taille, augmentation=args.augmentation)
    print("Classes :", classes)
    print(f"Train : {len(loader_train.dataset)} | Valid : {len(loader_valid.dataset)} | "
          f"Test : {len(loader_test.dataset)} images")

    modele = TinyCNN(len(classes)).to(appareil)
    nb_parametres = sum(p.numel() for p in modele.parameters())
    print(f"Parametres du modele : {nb_parametres:,}")

    critere = nn.CrossEntropyLoss()
    optimiseur = torch.optim.Adam(modele.parameters(), lr=args.lr)

    # Scheduler (Phase 5 du cours) : grand LR au debut pour avancer vite,
    # puis plus petit pour se stabiliser. Ex. 50 epochs : LR / 10 a l'epoch 25, puis a 37.
    scheduler = None
    if args.scheduler:
        jalons = [args.epochs // 2, args.epochs * 3 // 4]
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optimiseur, milestones=jalons, gamma=0.1)
        print("Scheduler : LR divise par 10 aux epochs", jalons)

    historique = []
    meilleure_acc = 0.0
    debut = time.time()

    for epoch in range(1, args.epochs + 1):
        loss_train, acc_train = une_epoch(modele, loader_train, critere, appareil, optimiseur)
        loss_valid, acc_valid = une_epoch(modele, loader_valid, critere, appareil)

        lr_actuel = optimiseur.param_groups[0]["lr"]
        if scheduler is not None:
            scheduler.step()   # UNE fois par epoch (pas par lot)

        historique.append(dict(epoch=epoch, lr=lr_actuel, loss_train=loss_train, acc_train=acc_train,
                               loss_valid=loss_valid, acc_valid=acc_valid))
        print(f"Epoch {epoch:3d} | lr {lr_actuel:.0e} | loss train {loss_train:.3f}  valid {loss_valid:.3f} | "
              f"acc train {acc_train:.1%}  valid {acc_valid:.1%}")

        # On garde le meilleur modele (selon la validation)
        if acc_valid > meilleure_acc:
            meilleure_acc = acc_valid
            torch.save(modele.state_dict(), os.path.join(dossier_resultats, "meilleur_modele.pth"))

        # On redessine les courbes a chaque epoch (on peut les regarder pendant l'entrainement)
        tracer_courbes(historique, os.path.join(dossier_resultats, "courbes.png"))

    with open(os.path.join(dossier_resultats, "historique.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=historique[0].keys())
        writer.writeheader()
        writer.writerows(historique)

    minutes = (time.time() - debut) / 60
    print(f"\nTermine en {minutes:.1f} min. Meilleure accuracy valid : {meilleure_acc:.1%}")

    # ---- Evaluation finale sur le TEST, avec le meilleur modele (une seule fois !)
    modele.load_state_dict(torch.load(os.path.join(dossier_resultats, "meilleur_modele.pth")))
    loss_test, acc_test = une_epoch(modele, loader_test, critere, appareil)
    print(f"Accuracy TEST : {acc_test:.1%}")
    evaluer_par_classe(modele, loader_test, classes, appareil, dossier_resultats)
    print("Resultats dans :", dossier_resultats)


def evaluer_par_classe(modele, loader, classes, appareil, dossier_resultats):
    """Matrice de confusion : ligne = vraie fleur, colonne = fleur predite."""
    n = len(classes)
    matrice = torch.zeros(n, n, dtype=torch.long)
    modele.eval()
    with torch.no_grad():
        for images, etiquettes in loader:
            predictions = modele(images.to(appareil)).argmax(1).cpu()
            for vrai, predit in zip(etiquettes, predictions):
                matrice[vrai, predit] += 1

    print("\nAccuracy par classe (test) :")
    for i, nom in enumerate(classes):
        total = matrice[i].sum().item()
        print(f"  {nom:10s} {matrice[i, i].item() / total:.1%}  ({total} images)")

    with open(os.path.join(dossier_resultats, "matrice_confusion.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["vrai \\ predit"] + classes)
        for i, nom in enumerate(classes):
            writer.writerow([nom] + matrice[i].tolist())


# Obligatoire sous Windows quand le DataLoader utilise plusieurs workers
if __name__ == "__main__":
    main()
