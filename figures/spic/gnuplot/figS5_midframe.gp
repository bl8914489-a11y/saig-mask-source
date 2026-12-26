# Fig. S5: middle-frame vs first-frame gate, video level (data/figS5_midframe.dat; n = 3 sequences).
load 'gnuplot/style.gp'
set terminal pdfcairo size 3.4in,2.8in font FONT.',8' enhanced
set output 'out/supp/Fig_S5.pdf'
array C[3]=[C_CAM,C_DOG,C_FLA]; array PT[3]=[7,5,9]; array DT[3]=[1,2,3]; array N[3]=['camel','dog','flamingo']
set lmargin 8; set rmargin 2; set tmargin 2.2; set bmargin 3.6
set xrange [-0.3:3.3]; set yrange [0.15:1.1]; set ytics 0.2,0.2,1.0 format '%.1f'
set xtics ("B0" 0, "Prior gate" 1, "Gate\n(frame 0)" 2, "Gate\n(frame 6)" 3) scale 0 font FONT.',7'
set grid ytics lc rgb '#EDEDED' lw 0.5
set ylabel 'ID-S (DINOv2 CLS cosine)' offset 1,0
set arrow 1 from 2,1.03 to 3,1.03 heads size screen 0.008,30 lw 0.8 lc rgb '#000000'
set label 1 'AUROC +0.19 → ID-S ≤ +0.016' at 2.5,1.07 center font FONT.',7'
set key at graph 0.98,0.03 right bottom Left reverse samplen 2 font FONT.',7'
set clip two
plot for [k=1:3] 'data/figS5_midframe.dat' u 1:(column(1+k)) skip 2 w lp lw 1.4 pt PT[k] ps 0.6 dt DT[k] lc rgb C[k] t N[k]
