"""Send predictions for a 1.27 dataset to the organisers' scoring server and log the result."""
import json, os, sys, time
from data import SCORING_DIR, D127

sys.path.insert(0, SCORING_DIR)
import scoring_client as ch  # noqa: E402

LOG = os.path.join(os.path.dirname(__file__), "results", "server_scores.jsonl")


def check(predictions, dataset, tag, maps=False):
    ch._show_png = lambda *a, **k: None          # maps are saved to disk instead of displayed
    res = ch.check(predictions, dataset, data_dir=D127, verbose=True, show_maps=maps,
                   maps_per_group=1 if maps else 0)
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    with open(LOG, "a") as f:
        f.write(json.dumps(dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), tag=tag, dataset=dataset,
                                overall=res["overall"], by_group=res["by_group"])) + "\n")
    if maps:
        ch.save_error_maps(res, os.path.join(os.path.dirname(LOG), f"maps_{tag}_{dataset}"))
    return res
