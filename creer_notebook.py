"""
creer_notebook.py : fabrique colab/tous_les_tests.ipynb a partir des fichiers .py du projet.

A relancer apres chaque modification du code :   python creer_notebook.py
(le notebook contient une copie du code, ecrite avec %%writefile dans Colab)
"""

import json
import os

FICHIERS_CODE = ["dataset.py", "entrainement.py", "train_cnn.py", "train_transfer.py"]

# (nom de l'experience, script, options). Une seule option change par rapport a la reference.
EXPERIENCES = {
    "Reference + Phase 6 : Data Augmentation (Adam 1e-3, 30 epochs)": [
        ("cnn_base", "train_cnn.py", "--aug aucune --epochs 30"),
        ("cnn_aug_flip", "train_cnn.py", "--aug flip --epochs 30"),
        ("cnn_aug_crop_flip", "train_cnn.py", "--aug crop_flip --epochs 30"),
        ("cnn_aug_complete", "train_cnn.py", "--aug complete --epochs 30"),
    ],
    "Phase 5 : Scheduler (augmentation complete, 50 epochs)": [
        ("cnn_adam_scheduler", "train_cnn.py", "--aug complete --scheduler --epochs 50"),
        ("cnn_sgd_scheduler", "train_cnn.py", "--optimiseur sgd --aug complete --scheduler --epochs 50"),
    ],
    "Etape 4 : Transfer Learning MobileNetV2 (20 epochs)": [
        ("mnv2_fe", "train_transfer.py", "--mode feature_extraction --aug aucune"),
        ("mnv2_fe_aug", "train_transfer.py", "--mode feature_extraction --aug complete"),
        ("mnv2_ft", "train_transfer.py", "--mode fine_tuning --aug aucune --depart {RACINE}/mnv2_fe/meilleur_modele.pth"),
        ("mnv2_ft_aug", "train_transfer.py", "--mode fine_tuning --aug complete --depart {RACINE}/mnv2_fe_aug/meilleur_modele.pth"),
    ],
    "Phase 3 : SGD contre Adam (sans augmentation, 30 epochs)": [
        ("cnn_sgd", "train_cnn.py", "--optimiseur sgd --aug aucune --epochs 30"),
    ],
    "Phase 4 : sans BatchNorm (sans augmentation, 30 epochs)": [
        ("cnn_sans_bn", "train_cnn.py", "--sans_batchnorm --aug aucune --epochs 30"),
    ],
    "Phase 1 : learning rate Adam (sans augmentation, 20 epochs)": [
        ("cnn_lr_1e-5", "train_cnn.py", "--lr 1e-5 --epochs 20"),
        ("cnn_lr_1e-4", "train_cnn.py", "--lr 1e-4 --epochs 20"),
        ("cnn_lr_1e-3", "train_cnn.py", "--lr 1e-3 --epochs 20"),
        ("cnn_lr_1e-2", "train_cnn.py", "--lr 1e-2 --epochs 20"),
        ("cnn_lr_1e-1", "train_cnn.py", "--lr 1e-1 --epochs 20"),
    ],
    "Phase 2 : learning rate fin autour de 1e-3 (20 epochs)": [
        ("cnn_lr_3e-4", "train_cnn.py", "--lr 3e-4 --epochs 20"),
        ("cnn_lr_5e-4", "train_cnn.py", "--lr 5e-4 --epochs 20"),
        ("cnn_lr_2e-3", "train_cnn.py", "--lr 2e-3 --epochs 20"),
    ],
    "Phase 7 : Better CNN, bloc double (meme config que cnn_adam_scheduler)": [
        ("cnn_double", "train_cnn.py", "--bloc double --aug complete --scheduler --epochs 50"),
    ],
    "Resolution : 64x64 (meme config que cnn_adam_scheduler)": [
        ("cnn_64px", "train_cnn.py", "--taille 64 --aug complete --scheduler --epochs 50"),
    ],
}

# Experiences repetees 3 fois (la 1re fois = experience ci-dessus, puis _r2 et _r3),
# pour avoir moyenne +- ecart-type. Ordre = priorite (si le quota GPU s'arrete).
A_REPETER = ["cnn_base", "cnn_aug_flip", "cnn_aug_crop_flip", "cnn_aug_complete",
             "mnv2_fe", "mnv2_fe_aug", "mnv2_ft", "mnv2_ft_aug",
             "cnn_sans_bn", "cnn_sgd", "cnn_adam_scheduler", "cnn_sgd_scheduler",
             "cnn_double", "cnn_64px"]
REPETITIONS = [2, 3]

# Groupes de courbes a superposer (accuracy de validation)
COMPARAISONS = {
    "phase1-2_learning_rate": ["cnn_lr_1e-5", "cnn_lr_1e-4", "cnn_lr_3e-4", "cnn_lr_5e-4",
                               "cnn_lr_1e-3", "cnn_lr_2e-3", "cnn_lr_1e-2", "cnn_lr_1e-1"],
    "phase3_optimiseur": ["cnn_base", "cnn_sgd"],
    "phase4_batchnorm": ["cnn_base", "cnn_sans_bn"],
    "phase5_scheduler": ["cnn_aug_complete", "cnn_adam_scheduler", "cnn_sgd_scheduler"],
    "phase6_augmentation": ["cnn_base", "cnn_aug_flip", "cnn_aug_crop_flip", "cnn_aug_complete"],
    "phase7_bloc_double": ["cnn_adam_scheduler", "cnn_double"],
    "resolution": ["cnn_64px", "cnn_adam_scheduler"],
    "transfer_learning": ["mnv2_fe", "mnv2_fe_aug", "mnv2_ft", "mnv2_ft_aug", "cnn_adam_scheduler"],
}


def md(texte):
    return {"cell_type": "markdown", "metadata": {}, "source": texte}


def code(texte):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": texte}


cellules = [
    md("# Flower classifier - tous les tests\n\n"
       "1. Execution > Modifier le type d'execution > **GPU T4**\n"
       "2. Verifier `CHEMIN_ZIP` ci-dessous\n"
       "3. Execution > **Tout executer**\n\n"
       "Les resultats sont ecrits **directement dans le Drive**. Si Colab se deconnecte, "
       "relancer *Tout executer* : les experiences deja terminees sont sautees."),
    code("import torch\nprint('GPU :', torch.cuda.is_available(), "
         "torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"),
    code("import os\nfrom google.colab import drive\ndrive.mount('/content/drive')\n\n"
         "CHEMIN_ZIP = '/content/drive/MyDrive/flower-classifier/processed_data.zip'\n"
         "RACINE = '/content/drive/MyDrive/flower-classifier/resultats'\n"
         "os.makedirs(RACINE, exist_ok=True)\n\n"
         "if not os.path.isdir('processed_data'):\n"
         "    !unzip -q -o \"{CHEMIN_ZIP}\"\n"
         "!ls processed_data"),
]
for fichier in FICHIERS_CODE:
    with open(fichier, encoding="utf-8") as f:
        cellules.append(code(f"%%writefile {fichier}\n" + f.read()))

cellules.append(code(
    "import subprocess, sys\n\n"
    "def lancer(nom, script, options):\n"
    "    \"\"\"Lance une experience, sauf si elle est deja terminee (resume.json existe).\"\"\"\n"
    "    if os.path.exists(f'{RACINE}/{nom}/resume.json'):\n"
    "        print('Deja fait :', nom)\n"
    "        return\n"
    "    options = options.replace('{RACINE}', RACINE)\n"
    "    commande = [sys.executable, script, *options.split(), '--nom', nom, '--racine', RACINE]\n"
    "    print('=' * 70, '\\n', ' '.join(commande[1:]))\n"
    "    processus = subprocess.Popen(commande, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)\n"
    "    for ligne in processus.stdout:\n"
    "        print(ligne, end='')\n"
    "    if processus.wait() != 0:\n"
    "        print('ERREUR dans', nom)"))

for titre, liste in EXPERIENCES.items():
    cellules.append(md(f"## {titre}"))
    lignes = [f"lancer({nom!r}, {script!r}, {options!r})" for nom, script, options in liste]
    cellules.append(code("\n".join(lignes)))

# Repetitions : meme configuration, autre graine (le decoupage des images ne change pas)
toutes = {nom: (script, options) for liste in EXPERIENCES.values() for nom, script, options in liste}
for k in REPETITIONS:
    cellules.append(md(f"## Repetition {k} (graine {k}) des experiences principales"))
    lignes = []
    for nom in A_REPETER:
        script, options = toutes[nom]
        # le fine tuning de la repetition k part de la feature extraction de la repetition k
        options = options.replace("/mnv2_fe/", f"/mnv2_fe_r{k}/").replace("/mnv2_fe_aug/", f"/mnv2_fe_aug_r{k}/")
        lignes.append(f"lancer({nom + f'_r{k}'!r}, {script!r}, {options + f' --graine {k}'!r})")
    cellules.append(code("\n".join(lignes)))

cellules.append(md("## Tableau comparatif\n\n"
                   "`tableau_comparatif.csv` : une ligne par entrainement.  \n"
                   "`tableau_moyennes.csv` : une ligne par configuration, moyenne et ecart-type "
                   "sur les repetitions (`n` = nombre de repetitions)."))
cellules.append(code(
    "import json, glob, re\nimport pandas as pd\n\n"
    "lignes = []\n"
    "for chemin in sorted(glob.glob(f'{RACINE}/*/resume.json')):\n"
    "    r = json.load(open(chemin))\n"
    "    r.update({f'test_{k}': v for k, v in r.pop('acc_par_classe').items()})\n"
    "    r['config'] = re.sub(r'_r\\d+$', '', r['nom'])   # cnn_base_r2 -> cnn_base\n"
    "    lignes.append(r)\n"
    "tableau = pd.DataFrame(lignes)\n"
    "colonnes = ['nom', 'config', 'modele', 'optimiseur', 'lr', 'aug', 'scheduler', 'epochs',\n"
    "            'acc_train_finale', 'meilleure_acc_valid', 'acc_test', 'minutes']\n"
    "colonnes += [c for c in tableau.columns if c.startswith('test_')]\n"
    "tableau = tableau[[c for c in colonnes if c in tableau.columns]].sort_values('acc_test', ascending=False)\n"
    "tableau.to_csv(f'{RACINE}/tableau_comparatif.csv', index=False)\n\n"
    "# Moyenne +- ecart-type par configuration\n"
    "scores = ['acc_train_finale', 'meilleure_acc_valid', 'acc_test'] + \\\n"
    "         [c for c in tableau.columns if c.startswith('test_')]\n"
    "groupes = tableau.groupby('config')\n"
    "moyennes = groupes[scores].mean().add_suffix('_moy')\n"
    "ecarts = groupes[scores].std().add_suffix('_std')\n"
    "moyennes.insert(0, 'n', groupes.size())\n"
    "moyennes = moyennes.join(ecarts[['acc_test_std', 'meilleure_acc_valid_std']])\n"
    "moyennes = moyennes.sort_values('acc_test_moy', ascending=False)\n"
    "moyennes.to_csv(f'{RACINE}/tableau_moyennes.csv')\n"
    "pd.options.display.float_format = '{:.3f}'.format\n"
    "moyennes[['n', 'acc_test_moy', 'acc_test_std', 'meilleure_acc_valid_moy', 'acc_train_finale_moy']]"))

cellules.append(md("## Courbes superposees (accuracy de validation)\n\n"
                   "Trait = moyenne des repetitions, zone coloree = +- 1 ecart-type."))
cellules.append(code(
    "import matplotlib.pyplot as plt\n\n"
    f"COMPARAISONS = {json.dumps(COMPARAISONS, indent=4)}\n\n"
    "def historiques(config):\n"
    "    \"\"\"Tous les historique.csv d'une configuration (repetition 1, _r2, _r3...).\"\"\"\n"
    "    chemins = [f'{RACINE}/{config}/historique.csv'] + sorted(glob.glob(f'{RACINE}/{config}_r*/historique.csv'))\n"
    "    return [pd.read_csv(c) for c in chemins if os.path.exists(c)]\n\n"
    "os.makedirs(f'{RACINE}/comparaisons', exist_ok=True)\n"
    "for titre, noms in COMPARAISONS.items():\n"
    "    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4))\n"
    "    for nom in noms:\n"
    "        hs = historiques(nom)\n"
    "        if not hs:\n"
    "            continue\n"
    "        for ax, colonne in [(ax1, 'acc_valid'), (ax2, 'loss_valid')]:\n"
    "            valeurs = pd.concat([h.set_index('epoch')[colonne] for h in hs], axis=1)\n"
    "            moy, std = valeurs.mean(axis=1), valeurs.std(axis=1).fillna(0)\n"
    "            ligne, = ax.plot(moy.index, moy, label=f'{nom} (n={len(hs)})')\n"
    "            ax.fill_between(moy.index, moy - std, moy + std, alpha=0.2, color=ligne.get_color())\n"
    "    ax1.set_title(f'{titre} : accuracy valid'); ax1.set_xlabel('epoch'); ax1.legend(fontsize=8)\n"
    "    ax2.set_title(f'{titre} : loss valid'); ax2.set_xlabel('epoch'); ax2.legend(fontsize=8)\n"
    "    fig.tight_layout()\n"
    "    fig.savefig(f'{RACINE}/comparaisons/{titre}.png')\n"
    "    plt.show()"))

cellules.append(md("## Telecharger tous les resultats (sans les modeles .pth)"))
cellules.append(code(
    "!cd \"{RACINE}/..\" && zip -q -r /content/resultats.zip resultats -x '*.pth'\n"
    "from google.colab import files\nfiles.download('/content/resultats.zip')"))

notebook = {"cells": cellules,
            "metadata": {"accelerator": "GPU",
                         "kernelspec": {"name": "python3", "display_name": "Python 3"}},
            "nbformat": 4, "nbformat_minor": 5}
os.makedirs("colab", exist_ok=True)
with open("colab/tous_les_tests.ipynb", "w", encoding="utf-8") as f:
    json.dump(notebook, f, ensure_ascii=False, indent=1)
nb = sum(len(v) for v in EXPERIENCES.values())
print(f"colab/tous_les_tests.ipynb cree : {nb} experiences")
