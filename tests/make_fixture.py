"""Generate a small synthetic fixture with the same file layout and columns as the
PetFinder.my starter datasets, so the notebook and the web parity test can run in CI
without the competition data. Values are random and carry no real-world meaning.

Usage: python tests/make_fixture.py OUTPUT_DIR [N_ROWS]
"""
import os
import sys

import numpy as np
import pandas as pd

WORDS_EN = ("cute friendly playful healthy kitten puppy vaccinated dewormed loves people "
            "active gentle shy found rescued street adopt home needs care spayed neutered "
            "good with kids indoor trained litter food toilet calm energetic").split()
WORDS_MS = "comel manja sihat anak kucing anjing jumpa jalan rumah baru suka main makan".split()
WORDS_ZH = ["可爱", "健康", "领养", "小猫", "小狗", "亲人"]


def main(out_dir: str, n: int = 3000, seed: int = 7) -> None:
    rng = np.random.default_rng(seed)
    adopt = os.path.join(out_dir, "petfinder-adoption-prediction")
    os.makedirs(os.path.join(adopt, "train"), exist_ok=True)

    breeds = [(i, 1 if i < 241 else 2, f"Breed {i}") for i in range(1, 308)]
    pd.DataFrame(breeds, columns=["BreedID", "Type", "BreedName"]).to_csv(
        os.path.join(adopt, "breed_labels.csv"), index=False)
    colors = ["Black", "Brown", "Golden", "Yellow", "Cream", "Gray", "White"]
    pd.DataFrame({"ColorID": range(1, 8), "ColorName": colors}).to_csv(
        os.path.join(adopt, "color_labels.csv"), index=False)
    states = {41336: "Johor", 41325: "Kedah", 41367: "Kelantan", 41401: "Kuala Lumpur",
              32: "Labuan", 41415: "Melaka", 41324: "Negeri Sembilan", 41332: "Pahang",
              41335: "Perak", 41330: "Perlis", 41380: "Pulau Pinang", 41327: "Sabah",
              41345: "Sarawak", 41326: "Selangor", 41361: "Terengganu"}
    pd.DataFrame({"StateID": list(states), "StateName": list(states.values())}).to_csv(
        os.path.join(adopt, "state_labels.csv"), index=False)

    typ = rng.choice([1, 2], n, p=[0.55, 0.45])
    age = np.clip(rng.gamma(1.2, 8, n).astype(int), 0, 200)
    photo = rng.choice(range(0, 13), n).astype(float)
    n_rescuers = max(50, n // 6)
    rescuer = rng.zipf(1.6, n) % n_rescuers
    latent = 0.02 * age - 0.15 * photo + 0.3 * (typ == 1) + rng.normal(0, 1, n)
    speed = np.digitize(latent, np.quantile(latent, [0.03, 0.24, 0.5, 0.72]))

    def desc(i: int) -> str:
        k = rng.integers(0, 60)
        pool = WORDS_EN if rng.random() < 0.8 else WORDS_MS + WORDS_ZH
        return "" if k == 0 else " ".join(rng.choice(pool, k))

    df = pd.DataFrame({
        "Type": typ,
        "Name": ["Milo" if r < 0.9 else None for r in rng.random(n)],
        "Age": age,
        "Breed1": np.where(typ == 1, rng.choice([307, 179, 205], n), rng.choice([266, 265, 299], n)),
        "Breed2": rng.choice([0, 0, 0, 307, 266], n),
        "Gender": rng.choice([1, 2, 3], n),
        "Color1": rng.integers(1, 8, n),
        "Color2": rng.choice([0, 2, 7], n),
        "Color3": rng.choice([0, 0, 7], n),
        "MaturitySize": rng.choice([1, 2, 3, 4], n),
        "FurLength": rng.choice([1, 2, 3], n),
        "Vaccinated": rng.choice([1, 2, 3], n),
        "Dewormed": rng.choice([1, 2, 3], n),
        "Sterilized": rng.choice([1, 2, 3], n),
        "Health": rng.choice([1, 1, 1, 2, 3], n),
        "Quantity": rng.choice([1, 1, 1, 2, 3, 5], n),
        "Fee": rng.choice([0, 0, 0, 50, 100, 300], n),
        "State": rng.choice(list(states), n),
        "RescuerID": [f"r{r:05d}" for r in rescuer],
        "VideoAmt": rng.choice([0, 0, 0, 0, 1], n),
        "Description": [desc(i) for i in range(n)],
        "PetID": [f"p{i:06d}" for i in range(n)],
        "PhotoAmt": photo,
        "AdoptionSpeed": speed,
    })
    df.to_csv(os.path.join(adopt, "train", "train.csv"), index=False)

    paw = os.path.join(out_dir, "petfinder-pawpularity-score")
    os.makedirs(paw, exist_ok=True)
    m = max(1000, n // 2)
    flags = ["Subject Focus", "Eyes", "Face", "Near", "Action", "Accessory",
             "Group", "Collage", "Human", "Occlusion", "Info", "Blur"]
    pdf = pd.DataFrame({"Id": [f"{i:032x}" for i in range(m)]})
    for f in flags:
        pdf[f] = (rng.random(m) < 0.3).astype(int)
    pdf["Pawpularity"] = np.clip(rng.normal(38, 20, m), 1, 100).round().astype(int)
    pdf.to_csv(os.path.join(paw, "train.csv"), index=False)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 3000)
