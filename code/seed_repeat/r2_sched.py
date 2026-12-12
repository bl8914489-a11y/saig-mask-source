"""Job scheduler for the seed-repeat and bear-rerun round (started by run_a800.sh with N workers).

Each job: name, needs (files), out (file), cmd, env. If out exists the job is skipped (resumable).
Workers share one job table and claim jobs with O_EXCL lock files; jobs whose inputs are not ready wait.
Logs: <HOME>/r2.log (timestamped START/DONE/FAIL/SKIP), per job <OUT>/logs_r2/<name>.log,
ledger <OUT>/results_r2/runlog_r2.csv (name, seed, worker, start, end, wall_s, rc).

Only new files are written; originals under <FADE> (bear.pt etc.) are never overwritten. The bear rerun
uses the stem bear49 everywhere (input/bear49.mp4, mask/bear49.pt, inversion/bear49.pt, none_/gt_bear49.pt).
Seeds (from reading the source):
  - edit.py -> use_deterministic(): upstream fixes seed=0 and enables cudnn.deterministic,
    use_deterministic_algorithms(True) and CUBLAS_WORKSPACE_CONFIG=:4096:8. Editing starts from the end of the
    inversion trajectory and draws no random numbers, so the editing seed has no effect.
    SAIG_SEED overrides that value (default 0, as upstream) and is recorded only.
  - ddim_inversion.py: --seed 42 is passed to the DDIM generator, which is unused at eta=0; the actual random
    source is vae.encode(...).latent_dist.sample() on the global RNG, which upstream never seeds, so the main
    set used the torch default seed. seed=orig reuses the main-set inversion; seed=1/2 call
    torch.manual_seed(s) in inv_r2.py before inversion, then g_id and the gate map are re-exported.
  - generate_mask.py (SAM automatic segmentation + CLIP selection): no explicit randomness; masks are reused.
"""
import csv, os, subprocess, sys, time, socket

F = "<FADE>"; M = "<MODEL>/CogVideoX-5b"
V = "python"
OUT = "<OUT>/output_r2"; LOGD = "<OUT>/logs_r2"; RES = "<OUT>/results_r2"; LOCK = OUT + "/.locks"
LOG = "<HOME>/r2.log"; LED = RES + "/runlog_r2.csv"
for d in (OUT, LOGD, RES, LOCK): os.makedirs(d, exist_ok=True)

INP = {"bear": "bear49"}   # bear uses the new common-format input
TGT = {"bear": "panda", "camel": "horse", "dog": "wolf", "flamingo": "swan"}
SUB = {"bear": "bear", "camel": "camel", "dog": "dog", "flamingo": "flamingo"}
BASE_ENV = {"CUBLAS_WORKSPACE_CONFIG": ":4096:8", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_ENDPOINT": "https://huggingface.co", "HF_HUB_ENABLE_HF_TRANSFER": "0", "PYTHONHASHSEED": "0"}

JOBS = []
def job(name, cmd, out, needs=(), env=None, seed=""):
    JOBS.append(dict(name=name, cmd=cmd, out=out, needs=list(needs), env=env or {}, seed=seed))

def edit(arm, seq, tag, seed, mask, gate=None):
    """arm: b0/b1/b1c/m5_nomask/m6_gtmask; tag: input/inversion file stem (camel or camel_s1)"""
    out = f"{OUT}/{arm}_{seq}_s{seed}.mp4"
    env = {"SAIG_SEED": "0" if seed == "orig" else seed}
    needs = [f"{F}/inversion/{tag}.pt", f"{F}/mask/{mask}.pt"]
    if gate:
        env["SAIG_GID"] = gate; needs.append(gate)
    cmd = (f"{V} edit.py --model_path {M} --init_prompt 'a {SUB[seq]}' --edit_prompt 'a {TGT[seq]}' "
           f"--device cuda:0 --dtype bf16 --input_video_path input/{INP.get(seq, seq)}.mp4 --latent_trajectory_path inversion/{tag}.pt "
           f"--mask_path mask/{mask}.pt --config_path configs/bear.yaml --fps 4 --output_video_path {out}")
    job(f"{arm}_{seq}_s{seed}", cmd, out, needs, env, seed)

def gid_chain(seq, tag, seed):
    """inversion (if needed) -> g_id (SAIG_GID_LAYERS=2,3, as in the main set) -> 60x90 gate map"""
    g = f"{F}/saig_out/{tag}_gid.npy"; gm = f"{F}/masks/gid_{tag}.npy"
    job(f"gid_{tag}", f"{V} <REPO>/code/gid/export_gid.py --video input/{tag}.mp4 --out saig_out/{tag}_gid.npy --frames 13",
        g, [f"{F}/inversion/{tag}.pt", f"{F}/mask/{tag}.pt", f"{F}/input/{tag}.mp4"],
        {"SAIG_CAPTURE": "1", "SAIG_GID_LAYERS": "2,3", "SAIG_SEED": "0" if seed == "orig" else seed}, seed)
    job(f"gatemap_{tag}", f"{V} <REPO>/code/gid/gatemap_r2.py {g} {gm}", gm, [g], seed=seed)
    return gm

# ---------------- bear rerun in the common format ----------------
job("mask_bear49", f"{V} generate_mask.py --input_video input/bear49.mp4 --output_path mask/bear49.pt --ref_text 'a bear' --device cuda:0",
    f"{F}/mask/bear49.pt", [f"{F}/input/bear49.mp4"])
job("inv_bear49", f"{V} <REPO>/code/seed_repeat/inv_r2.py --model_path {M} --prompt 'a bear' --video_path input/bear49.mp4 "
    f"--output_path inversion/bear49.pt --fps 4 --device cuda:0", f"{F}/inversion/bear49.pt", [f"{F}/input/bear49.mp4"], seed="orig")
gm_bear = gid_chain("bear", "bear49", "orig")
job("m56masks_bear49", f"{V} <REPO>/code/control_arms/m56_masks.py bear49 bear", f"{F}/mask/gt_bear49.pt", [f"{F}/mask/bear49.pt"])
edit("b0", "bear", "bear49", "orig", "bear49")
edit("b1", "bear", "bear49", "orig", "bear49", gm_bear)
edit("b1c", "bear", "bear49", "orig", "bear49", f"{F}/masks/gid_center.npy")
edit("m5_nomask", "bear", "bear49", "orig", "none_bear49")
edit("m6_gtmask", "bear", "bear49", "orig", "gt_bear49")

# ---------------- 3 sequences x 3 seeds ----------------
for seed in ["orig", "1", "2"]:
    for seq in ["camel", "dog", "flamingo"]:
        if seed == "orig":
            tag = seq; gm = f"{F}/masks/gid_{seq}.npy"      # original main-set inversion / original g_id gate map
        else:
            tag = f"{seq}_s{seed}"
            job(f"inv_{tag}", f"{V} <REPO>/code/seed_repeat/inv_r2.py --model_path {M} --prompt 'a {SUB[seq]}' --video_path input/{seq}.mp4 "
                f"--output_path inversion/{tag}.pt --fps 4 --device cuda:0", f"{F}/inversion/{tag}.pt",
                [f"{F}/input/{seq}.mp4"], {"SAIG_INV_SEED": seed}, seed)
            gm = gid_chain(seq, tag, seed)
        mk = seq if seed == "orig" else tag   # mask/<tag>.pt is a symlink to the main-set mask
        edit("b0", seq, tag, seed, mk)
        edit("b1", seq, tag, seed, mk, gm)
        edit("b1c", seq, tag, seed, mk, f"{F}/masks/gid_center.npy")

def ts(): return time.strftime("%Y-%m-%d %H:%M:%S")
def logline(s):
    with open(LOG, "a") as f: f.write(f"[{ts()}] {s}\n")

def run(worker, only=None):
    if not os.path.exists(LED):
        with open(LED, "w") as f: f.write("name,seed,worker,start,end,wall_s,rc\n")
    jobs = [j for j in JOBS if (only is None or j["name"] in only)]
    while True:
        pending = [j for j in jobs if not os.path.exists(j["out"]) and not os.path.exists(f"{LOCK}/{j['name']}.fail")]
        if not pending: break
        ready = [j for j in pending if all(os.path.exists(n) for n in j["needs"]) and not os.path.exists(f"{LOCK}/{j['name']}.lock")]
        if not ready:
            running = [j for j in pending if os.path.exists(f"{LOCK}/{j['name']}.lock")]
            if not running:
                logline(f"W{worker} BLOCKED: {[j['name'] for j in pending]}"); break
            time.sleep(30); continue
        # reproduction check first (camel B1-gate), then bear rerun, then seed repeats
        PRIO = ["b0_camel_sorig", "b1_camel_sorig"]
        ready.sort(key=lambda x: PRIO.index(x["name"]) if x["name"] in PRIO else len(PRIO))
        j = ready[0]
        try:
            fd = os.open(f"{LOCK}/{j['name']}.lock", os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.close(fd)
        except FileExistsError:
            continue
        env = dict(os.environ); env.update(BASE_ENV); env.update(j["env"])
        logline(f"W{worker} START {j['name']} seed={j['seed']} env={j['env']}")
        t0 = time.time(); st = ts()
        with open(f"{LOGD}/{j['name']}.log", "a") as lf:
            lf.write(f"# {st} worker={worker} host={socket.gethostname()}\n# CMD {j['cmd']}\n# ENV {j['env']}\n"); lf.flush()
            rc = subprocess.call(j["cmd"], shell=True, cwd=F, env=env, stdout=lf, stderr=subprocess.STDOUT)
        wall = int(time.time() - t0)
        ok = rc == 0 and os.path.exists(j["out"])
        if j["env"].get("SAIG_GID") and ok:
            ok = "SAIG_GATE_APPLIED" in open(f"{LOGD}/{j['name']}.log", errors="replace").read()
        logline(f"W{worker} {'DONE' if ok else 'FAIL'} {j['name']} rc={rc} wall={wall}s")
        with open(LED, "a") as f: f.write(f"{j['name']},{j['seed']},{worker},{st},{ts()},{wall},{rc}\n")
        if not ok:
            open(f"{LOCK}/{j['name']}.fail", "w").write(str(rc))
        os.remove(f"{LOCK}/{j['name']}.lock")
    logline(f"W{worker} EXIT")

if __name__ == "__main__":
    if sys.argv[1] == "list":
        for j in JOBS: print(("DONE " if os.path.exists(j["out"]) else "todo ") + j["name"])
    else:
        only = set(sys.argv[2].split(",")) if len(sys.argv) > 2 else None
        run(sys.argv[1], only)
