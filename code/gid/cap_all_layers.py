import os, sys, runpy, torch
OUT="<HOME>/qk_all"; os.makedirs(OUT, exist_ok=True)
seq=sys.argv[1]
sys.argv=["edit.py","--model_path","<MODEL>/CogVideoX-5b",
          "--init_prompt","a subject","--edit_prompt","a subject",
          "--device","cuda:0","--dtype","bf16",
          "--input_video_path","input/%s.mp4"%seq,
          "--latent_trajectory_path","inversion/%s.pt"%seq,
          "--mask_path","mask/%s.pt"%seq,
          "--config_path","configs/all_layers.yaml","--fps","4",
          "--num_inference_steps","1","--output_video_path","output/_qk_all.mp4"]
sys.path.insert(0, os.getcwd())
try:
    runpy.run_path("edit.py", run_name="__main__")
except SystemExit:
    pass
except Exception as e:
    print("RUN_EXC", type(e).__name__, str(e)[:150], flush=True)
from diffusion_core.guiders import opt_guiders_cogvideo as og
sink=og.SAIG_SINK
print("SINK", len(sink), flush=True)
seen={}
for it in sink:
    li,q,k=it[0],it[1],it[2]
    if li in seen: continue
    seen[li]=1
    torch.save({"q":q,"k":k}, os.path.join(OUT,"%s_L%02d.pt"%(seq,li)))
print("SAVED_LAYERS", seq, sorted(seen), flush=True)
