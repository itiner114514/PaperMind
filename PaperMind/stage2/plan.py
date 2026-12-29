"""Bounded dev comparisons and pre-test selection. All specs are written to disk."""

from stage2.evaluate import WORK, config, read, save

BASE = ["base:896"]
NEAR = [*BASE, "base:800", "base:1024"]
MULTI = [*NEAR, "base:704", "base:1280"]
MIXED = [f"mixed/net{i}.pt" for i in (42, 73, 101)]


def trials():
    runs = {"control": config(BASE, [])}
    for tag in ["in_sample", "holdout", "mixed"]:
        runs[tag] = config(BASE, [tag + "/net42.pt"])
    runs.update(
        {
            "rank": config(BASE, MIXED, offset=(0, 0, 0), decay=0),
            "edges": config(BASE, MIXED, alpha=0, offset=(1, 1, 1), decay=0),
            "both": config(BASE, MIXED, offset=(1, 1, 1), decay=0),
            "single": config(BASE, MIXED),
            "near_raw": config(NEAR, []),
            "multi_raw": config(MULTI, []),
            "near": config(NEAR, MIXED),
            "multi": config(MULTI, MIXED),
            "near_rank": config(NEAR, MIXED, offset=(0, 0, 0), decay=0),
            "multi_rank": config(MULTI, MIXED, offset=(0, 0, 0), decay=0),
        }
    )
    return runs


def sweep(choices):
    specs = {}
    for name, policy in choices.items():
        for th in [0.25, 0.32, 0.39, 0.46]:
            specs[f"{name}-{int(th * 100)}"] = {**policy, "threshold": th}
    return specs


def choose(data):
    # Choose the display threshold on validation layout F1 only.
    selected = {}
    for key, metrics in data["metrics"].items():
        name = key.rsplit("-", 1)[0]
        if (
            name not in selected
            or metrics["layout"]["f1"] > data["metrics"][selected[name]]["layout"]["f1"]
        ):
            selected[name] = key
    return {name: data["configs"][key] for name, key in selected.items()}


if __name__ == "__main__":
    import sys

    phase = sys.argv[1]
    if phase == "trials":
        save(WORK / "trials.json", trials())
    elif phase == "sweep":
        runs = trials()
        save(
            WORK / "sweep.json",
            sweep({k: runs[k] for k in ("single", "near", "multi")}),
        )
    elif phase == "official":
        specs = choose(read(WORK / "sweep-scores.json"))
        runs = {
            "official": config(["official:896"], []),
            "official_refined": config(["official:896"], MIXED),
        }
        for name, policy in specs.items():
            runs[name + "_ensemble"] = {
                **policy,
                "views": [*policy["views"], "official:896"],
            }
        save(WORK / "official-dev.json", runs)
    else:
        raise ValueError(phase)
