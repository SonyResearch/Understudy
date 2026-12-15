"""Generate images with Understudy for prompts and a reference set R.

    python scripts/generate.py run.reference=path/to/R 'run.prompts=["a plush toy on a bed"]'
    python scripts/generate.py backbone=sd35 preset=max run.reference=path/to/R \
        run.prompts_file=prompts.txt 'run.seeds=[0,1,2,3]'
    python scripts/generate.py preset=max --cfg job     # print the composed configuration

Requests, reference folders and the output are described in src/understudy/requests.py.
run.vanilla=true also writes the images of the unprotected model. The job can be split with
run.num_shards and run.shard_index, and a restarted job skips finished requests.
"""

import time

import hydra
from omegaconf import DictConfig

from understudy.config import to_config
from understudy.pipeline import Understudy
from understudy.requests import Output, load_requests, reference_groups, reference_key, shard_of


def log_of(r) -> dict:
    return {"route": r.route, "rounds": r.rounds, "retries": r.retries, "text": r.text, "log": r.log}


@hydra.main(config_path="../configs", config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    config = to_config(cfg)
    run = config.run
    if not run.reference:
        raise SystemExit("run.reference is required (a folder of reference images)")
    if run.method == "vanilla":
        raise SystemExit("run.method=vanilla is reserved for the unprotected model")
    requests = [r for r in load_requests(config)
                if shard_of(r.prompt_id, run.num_shards) == run.shard_index]
    groups = reference_groups(requests, run.reference)
    if run.name is not None and len(groups) > 1:
        raise SystemExit("run.name needs a single reference set")
    out = Output(config)
    done = out.done()

    def todo(req, method):
        # a request is one batch: redone as a whole, so that a restart gives the same images
        return any((method, req.prompt_id, s) not in done for s in req.seeds)

    model = Understudy(config)
    concept = config.rewrite.kind == "concept"
    kind = "features" if concept else "names"
    protect = [[r for r in reqs if todo(r, run.method)] for _, reqs in groups]
    if config.rewrite.max_rounds > 0 and run.name is None:
        # read every R before the rewriting LLM is loaded; the two do not fit on one GPU
        new = [paths for (paths, _), p in zip(groups, protect, strict=True)
               if p and out.stored(kind, reference_key(paths)) is None]
        for paths, value in zip(new, model.read_references(new) if new else [], strict=True):
            out.store(kind, reference_key(paths), value)
    for (paths, reqs), pending in zip(groups, protect, strict=True):
        if pending:
            value = run.name if run.name is not None else out.stored(kind, reference_key(paths))
            model.set_reference(paths, **({"features": value} if concept else {"name": value}))
            print(f"R: {paths[0].parent} ({len(paths)} images) name={model.name!r}", flush=True)
        for req in reqs:
            t = time.perf_counter()
            if run.vanilla and todo(req, "vanilla"):
                out.save("vanilla", req, model.vanilla(req.prompt, req.seeds), req.seeds)
            if req in pending:
                results = model.generate(req.prompt, req.seeds)
                out.save(run.method, req, [r.image for r in results], req.seeds,
                         [log_of(r) for r in results])
                routes = " ".join(r.route for r in results)
                print(f"{req.prompt_id}: {routes} ({time.perf_counter() - t:.1f}s)", flush=True)
    print(f"manifest: {out.write_manifest()}")


if __name__ == "__main__":
    main()
