"""
entrainement.py : code commun a train_cnn.py et train_transfer.py.

    une_epoch()          : une passe sur un DataLoader (train ou validation)
    entrainer()          : la boucle complete + sauvegarde des resultats
    evaluer_par_classe() : matrice de confusion sur le test
    tracer_courbes()     : graphiques loss / accuracy
"""

import csv
import json
import os
import time

import matplotlib
matplotlib.use("Agg")  # pour sauvegarder les graphiques sans fenetre
import matplotlib.pyplot as plt
import torch


# ---------------------------------------------------------------- Une epoch
def une_epoch(modele, loader, critere, appareil, optimiseur=None, partie_gelee=None):
    """Si optimiseur est donne : entrainement. Sinon : validation.

    partie_gelee : partie du modele dont les poids sont geles (transfer learning).
    On la laisse en mode eval pour que ses BatchNorm ne bougent pas.
    """
    entrainement = optimiseur is not None
    modele.train(entrainement)
    if entrainement and partie_gelee is not None:
        partie_gelee.eval()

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


# ---------------------------------------------------------------- Test
def evaluer_par_classe(modele, loader, classes, appareil, dossier_resultats):
    """Matrice de confusion : ligne = vraie fleur, colonne = fleur predite.
    Renvoie un dictionnaire {fleur: accuracy}."""
    n = len(classes)
    matrice = torch.zeros(n, n, dtype=torch.long)
    modele.eval()
    with torch.no_grad():
        for images, etiquettes in loader:
            predictions = modele(images.to(appareil)).argmax(1).cpu()
            for vrai, predit in zip(etiquettes, predictions):
                matrice[vrai, predit] += 1

    print("\nAccuracy par classe (test) :")
    acc_par_classe = {}
    for i, nom in enumerate(classes):
        total = matrice[i].sum().item()
        acc_par_classe[nom] = matrice[i, i].item() / total
        print(f"  {nom:10s} {acc_par_classe[nom]:.1%}  ({total} images)")

    with open(os.path.join(dossier_resultats, "matrice_confusion.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["vrai \\ predit"] + classes)
        for i, nom in enumerate(classes):
            writer.writerow([nom] + matrice[i].tolist())
    return acc_par_classe


# ---------------------------------------------------------------- Boucle complete
def entrainer(modele, loaders, classes, optimiseur, epochs, dossier_resultats, config,
              scheduler=None, partie_gelee=None):
    """Entraine, garde le meilleur modele (validation), evalue sur le test.

    Ecrit dans dossier_resultats : courbes.png, historique.csv, matrice_confusion.csv,
    meilleur_modele.pth et resume.json (config + scores, pour le tableau comparatif).
    """
    loader_train, loader_valid, loader_test = loaders
    appareil = next(modele.parameters()).device
    critere = torch.nn.CrossEntropyLoss()
    os.makedirs(dossier_resultats, exist_ok=True)
    chemin_modele = os.path.join(dossier_resultats, "meilleur_modele.pth")

    historique = []
    meilleure_acc, meilleure_epoch = 0.0, 0
    debut = time.time()

    for epoch in range(1, epochs + 1):
        loss_train, acc_train = une_epoch(modele, loader_train, critere, appareil,
                                          optimiseur, partie_gelee)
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
            meilleure_acc, meilleure_epoch = acc_valid, epoch
            torch.save(modele.state_dict(), chemin_modele)

        # On redessine les courbes a chaque epoch (on peut les regarder pendant l'entrainement)
        tracer_courbes(historique, os.path.join(dossier_resultats, "courbes.png"))

    with open(os.path.join(dossier_resultats, "historique.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=historique[0].keys())
        writer.writeheader()
        writer.writerows(historique)

    minutes = (time.time() - debut) / 60
    print(f"\nTermine en {minutes:.1f} min. Meilleure accuracy valid : {meilleure_acc:.1%}"
          f" (epoch {meilleure_epoch})")

    # ---- Evaluation finale sur le TEST, avec le meilleur modele (une seule fois !)
    modele.load_state_dict(torch.load(chemin_modele, map_location=appareil))
    _, acc_test = une_epoch(modele, loader_test, critere, appareil)
    print(f"Accuracy TEST : {acc_test:.1%}")
    acc_par_classe = evaluer_par_classe(modele, loader_test, classes, appareil, dossier_resultats)

    # Resume : ecrit EN DERNIER -> s'il existe, l'experience est terminee
    resume = dict(config, acc_train_finale=historique[-1]["acc_train"],
                  meilleure_acc_valid=meilleure_acc, meilleure_epoch=meilleure_epoch,
                  acc_test=acc_test, minutes=round(minutes, 1), acc_par_classe=acc_par_classe)
    with open(os.path.join(dossier_resultats, "resume.json"), "w") as f:
        json.dump(resume, f, indent=2)
    print("Resultats dans :", dossier_resultats)
    return resume
