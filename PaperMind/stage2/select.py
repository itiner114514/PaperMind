"""Selection rules must be run on dev data before sealing."""

from stage2.evaluate import POLICY, WORK, config, read, save
from stage2.plan import BASE, choose


def select():
    sweep = read(WORK / "sweep-scores.json")
    official = read(WORK / "official-dev-scores.json")
    choices = choose(sweep)
    candidates = {}
    for name, spec in choices.items():
        candidates[name] = (
            spec,
            next(sweep["metrics"][k] for k, v in sweep["configs"].items() if v == spec),
        )
    for name, metrics in official["metrics"].items():
        if name.endswith("_ensemble"):
            candidates[name] = (official["configs"][name], metrics)
    # Keep an unmodified full-C control, and require that improvements work at serving time.
    base = read(WORK / "trials-scores.json")["metrics"]["control"]
    allowed = {
        name: (c, m)
        for name, (c, m) in candidates.items()
        if m["layout"]["f1"] >= base["layout"]["f1"]
        and m["attach"]["f1"] >= base["attach"]["f1"]
    }
    if not allowed:
        raise RuntimeError("No detector improves both operational guard metrics")
    best = max(m["mAP50"] for c, m in allowed.values())
    # Prefer fewer YOLO passes inside a 0.30 percentage point dev tie.
    winner = min(
        (name for name, (c, m) in allowed.items() if m["mAP50"] >= best - 0.003),
        key=lambda name: (len(allowed[name][0]["views"]), -allowed[name][1]["mAP50"]),
    )
    primary = allowed[winner][0]
    policy = {
        "control": config(BASE, []),
        "official": official["configs"]["official"],
        "single": choices["single"],
        "matched": config(primary["views"], []),
        "primary": primary,
    }
    if POLICY.exists():
        raise FileExistsError(POLICY)
    save(POLICY, policy)
    save(
        WORK / "selection.json",
        {
            "winner": winner,
            "eligible": list(allowed),
            "validation": {k: m for k, (c, m) in candidates.items()},
        },
    )
    print(winner, primary)


if __name__ == "__main__":
    select()
