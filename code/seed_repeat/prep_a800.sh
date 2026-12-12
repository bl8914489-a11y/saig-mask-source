#!/bin/bash
# Preparation for the seed-repeat / bear-rerun round (adds files only; never overwrites or deletes). Log: <HOME>/r2_prep.log
exec > >(tee -a <HOME>/r2_prep.log) 2>&1
say(){ echo "[$(date '+%F %T')] $*"; }
F=<FADE>; V=python; D=<DATA>/DAVIS
say "PREP_A800 start host=$(hostname)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
$V -c "import torch,diffusers,transformers;print('ENV torch',torch.__version__,'cuda',torch.version.cuda,'diffusers',diffusers.__version__,'transformers',transformers.__version__)" || { say "ENV_FAIL venv310"; exit 1; }
df -h / | tail -1; du -sh $F/inversion/camel.pt
for s in bear camel dog flamingo; do
  [ -d $D/JPEGImages/480p/$s ] && [ -d $D/Annotations/480p/$s ] && say "DAVIS_OK $s $(ls $D/JPEGImages/480p/$s | wc -l) frames" || { say "DAVIS_MISSING $s"; exit 1; }
done
for f in inversion/camel.pt inversion/dog.pt inversion/flamingo.pt mask/camel.pt mask/dog.pt mask/flamingo.pt masks/gid_camel.npy masks/gid_dog.npy masks/gid_flamingo.npy masks/gid_center.npy input/camel.mp4 input/dog.mp4 input/flamingo.mp4 generate_mask.py ddim_inversion.py edit.py configs/bear.yaml; do
  [ -e $F/$f ] || { say "MISSING $F/$f"; exit 1; }
done
grep -q SAIG_GATE_APPLIED $F/diffusion_core/guiders/guidance_editing_cogvideo.py && say "PATCH_OK" || { say "PATCH_MISSING"; exit 1; }
command -v ffmpeg >/dev/null || { say "NO_FFMPEG"; exit 1; }
say "ffmpeg $(ffmpeg -version | head -1)"
mkdir -p <HOME>/input_r2
# Encoder consistency check: re-encode camel with the same command and compare frame hashes with the original input
ffmpeg -y -loglevel error -framerate 4 -start_number 0 -i $D/JPEGImages/480p/camel/%05d.jpg -frames:v 49 -c:v libx264 -pix_fmt yuv420p -crf 18 <HOME>/input_r2/camel.mp4
a=$(ffmpeg -loglevel error -i <HOME>/input_r2/camel.mp4 -f framemd5 - | grep -v '^#' | md5sum | cut -c1-12)
b=$(ffmpeg -loglevel error -i $F/input/camel.mp4 -f framemd5 - | grep -v '^#' | md5sum | cut -c1-12)
[ "$a" = "$b" ] && say "DECODE_MATCH camel $a" || say "DECODE_DIFF camel new=$a orig=$b (encoder version differs; bear49 is still built with the same command, noted in the paper)"
# Bear rerun: input in the common format (49 frames, 4 fps, 854x480), new stem bear49; input/bear.mp4 is left untouched
if [ ! -e $F/input/bear49.mp4 ]; then
  ffmpeg -y -loglevel error -framerate 4 -start_number 0 -i $D/JPEGImages/480p/bear/%05d.jpg -frames:v 49 -c:v libx264 -pix_fmt yuv420p -crf 18 $F/input/bear49.mp4
fi
say "INPUT bear49 $(ffprobe -v error -select_streams v:0 -count_frames -show_entries stream=width,height,nb_read_frames,r_frame_rate -of csv=p=0 $F/input/bear49.mp4)"
# Seed repeat: seed 1/2 inputs and masks are symlinks to the main-set originals (ln -sn: never overwrite)
cd $F
for s in camel dog flamingo; do for k in 1 2; do
  [ -e input/${s}_s$k.mp4 ] || ln -sn $s.mp4 input/${s}_s$k.mp4
  [ -e mask/${s}_s$k.pt ] || ln -sn $s.pt mask/${s}_s$k.pt
done; done
mkdir -p <OUT>/output_r2 <OUT>/logs_r2 <OUT>/results_r2
$V <REPO>/code/seed_repeat/r2_sched.py list
say PREP_DONE
