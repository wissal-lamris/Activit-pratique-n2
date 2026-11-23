# Lab PyTorch — Activité pratique N°2 : Modèles génératifs sur MNIST

**Wissal Lamris** — EMSI, 5e année IA & Data Science (5IADM)
Module *IA Générative Multi-Modale* — Pr. Mohamed YOUSSFI

Créer, entraîner, tester et explorer des modèles avec **PyTorch** sur le dataset **MNIST** (chiffres manuscrits 28 × 28) :
un modèle discriminatif comme point de départ, puis deux modèles génératifs, un auto-encodeur et un auto-encodeur variationnel (VAE).

## Contenu du dépôt

| Fichier | Contenu |
|---|---|
| `01_modele_discriminatif.ipynb` | Chargement de MNIST, classifieur 784 → 128 → 10, entraînement, accuracy (manuelle et `torcheval`), matrice de confusion |
| `02_autoencodeur.ipynb` | Auto-encodeur (code latent de dimension 2), reconstruction, espace latent, génération, interpolation, comparaison latent 2 / 16 |
| `03_vae.ipynb` | VAE (μ, log σ², reparamétrisation, perte BCE + KL), espace latent, génération depuis N(0, I), grille d'exploration, interpolation |
| `main.py` | Vérifie l'environnement (versions de PyTorch / torchvision, CPU ou GPU) |
| `pyproject.toml`, `uv.lock`, `.python-version` | Projet **uv** (Python 3.11) |

## Installation

```bash
uv sync
uv run main.py
```

Ouvrir ensuite les notebooks avec le noyau du dossier `.venv`.
MNIST est téléchargé automatiquement dans `./data` à la première exécution (dossier ignoré par Git).

Le projet a été créé avec les commandes :

```bash
uv init --python=3.11
uv venv
uv add ipykernel torch torchvision torcheval matplotlib numpy
```

## Partie 1 — Modèle discriminatif

Un modèle discriminatif apprend $P(y \mid x)$ : il reconnaît le chiffre d'une image, mais ne sait pas en créer une nouvelle.

- Réseau : `Flatten` → `Linear(784, 128)` → `ReLU` → `Linear(128, 10)`, soit 101 770 paramètres.
- Perte `CrossEntropyLoss`, optimiseur Adam (lr = 1e-3), lots de 128 images, 3 époques.

| Époque | Perte d'entraînement |
|---|---|
| 1 | 0,4115 |
| 2 | 0,1943 |
| 3 | 0,1375 |

**Accuracy sur le test : 96,31 %**, avec le même résultat à la main et avec `torcheval.MulticlassAccuracy`.

## Partie 2 — Auto-encodeur

`x → Encodeur → z (2 nombres) → Décodeur → x̂`. L'entraînement se fait sans label, avec une perte `MSELoss` sur 5 époques.

| Dimension latente | MSE de reconstruction (test) |
|---|---|
| 2 | 0,0434 |
| 16 | 0,0208 |

- **Reconstructions :** elles sont correctes mais floues avec 2 dimensions, et nettement plus fidèles avec 16.
- **Espace latent en 2D :** les chiffres forment des groupes sans qu'aucun label ait été utilisé. Mais ces groupes ont des formes irrégulières, avec des zones vides et une étendue très différente selon l'axe (z1 de −27 à 6, z2 de −17 à 16).
- **Génération :** le code latent *moyen* d'un chiffre donne une image reconnaissable, et l'interpolation 1 → 7 est progressive. En revanche, un code tiré au hasard donne souvent une image sans sens.
- **Limite :** l'espace latent n'est ni continu ni régulier, donc on ne sait pas où tirer de nouveaux codes. C'est ce qui motive le VAE.

## Partie 3 — Auto-encodeur variationnel (VAE)

L'encodeur produit une loi $\mathcal{N}(\mu, \sigma^2)$ au lieu d'un point. Le code est tiré avec l'astuce de reparamétrisation $z = \mu + \sigma \odot \varepsilon$.

$$\mathcal{L}_{VAE} = \text{BCE}(x, \hat{x}) + \beta \cdot D_{KL}\big(\mathcal{N}(\mu, \sigma^2)\,\|\,\mathcal{N}(0, I)\big), \qquad \beta = 1$$

Architecture : encodeur 784 → 256 → 64, deux sorties `fc_mu` et `fc_logvar` de dimension 2, puis décodeur 2 → 64 → 256 → 784 avec Sigmoid. Entraînement : Adam (lr = 1e-3) sur 20 époques.

| | Perte totale | Reconstruction (BCE) | KL |
|---|---|---|---|
| Époque 1 | 194,25 | 190,12 | 4,13 |
| Époque 20 | 143,96 | 137,61 | 6,35 |
| **Test** | **144,27** | **137,91** | **6,36** |

Valeurs moyennes par image. Sur le test, les moyennes μ valent environ (0,09 ; 0,00), avec un écart-type d'environ 1,1 sur chaque axe : l'espace latent est bien proche de $\mathcal{N}(0, I)$.

- **Espace latent :** les codes μ sont centrés autour de 0, dans un disque d'environ 3 écarts-types, avec peu de trous.
- **Génération :** un $z$ tiré dans $\mathcal{N}(0, I)$ puis décodé donne un chiffre plausible.
- **Exploration :** la grille 15 × 15 sur $[-3, 3]^2$ montre des transitions continues d'un chiffre à l'autre.

## Comparaison AE / VAE

| | Auto-encodeur | VAE |
|---|---|---|
| Sortie de l'encodeur | un point $z$ | une loi $\mathcal{N}(\mu, \sigma^2)$ |
| Perte | reconstruction | reconstruction + KL |
| Espace latent | irrégulier, zones vides | continu, proche de $\mathcal{N}(0, I)$ |
| Génération depuis un $z$ aléatoire | peu fiable | images plausibles |

Les résultats peuvent varier légèrement d'une machine à l'autre (CPU / GPU, versions des bibliothèques).
